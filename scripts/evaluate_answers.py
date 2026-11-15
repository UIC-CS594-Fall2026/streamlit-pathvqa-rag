import json
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import (
    ANSWER_RETRIEVAL_BATCH_SIZE,
    CHAT_MODEL,
    DATA_DIR,
    EMBED_MODEL,
    INDEX_DIR,
    OLLAMA_EMBED_BATCH_SIZE,
    PLIP_DEVICE,
    PLIP_MODEL,
    PLIP_NUM_THREADS,
    PLIP_TEXT_BATCH_SIZE,
)
from utils.evaluation_utils import (
    embed_ollama_questions,
    embed_plip_texts_isolated,
    retrieve_top_records,
)
from utils.ollama_utils import (
    generate_no_retrieval_response,
    generate_rag_response,
    generate_target_description_response,
)
from utils.pathvqa_utils import read_jsonl
from utils.query_utils import load_indices

SPLIT = 'test'
LIMIT = 500
SAMPLE_STRATEGY = 'random'
SEED = 2026
PROMPT_STYLE = 'assisted'
TOP_K = 5
MODE_RUNS = (
    {'mode': 'none', 'alpha': 0.5, 'summary': 'reports/final_test_none.json'},
    {'mode': 'hybrid', 'alpha': 0.5, 'summary': 'reports/final_test_hybrid.json'},
    {'mode': 'target_description', 'alpha': 0.5, 'summary': 'reports/final_test_oracle.json'},
)


def normalize(text):
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9 ]', ' ', str(text).lower())).strip()


def token_f1(prediction, reference):
    pred = normalize(prediction).split()
    gold = normalize(reference).split()
    if not pred or not gold:
        return float(pred == gold)
    pred_counts = {}
    gold_counts = {}
    for token in pred:
        pred_counts[token] = pred_counts.get(token, 0) + 1
    for token in gold:
        gold_counts[token] = gold_counts.get(token, 0) + 1
    overlap = sum(min(count, gold_counts.get(token, 0)) for token, count in pred_counts.items())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def answer_kind(answer):
    return 'yes_no' if normalize(answer) in {'yes', 'no'} else 'other'


def extract_yes_no(prediction):
    value = normalize(prediction)
    match = re.match(r'^(?:the answer is )?(yes|no)\b', value)
    return match.group(1) if match else None


def choose_indices(total, limit, strategy, seed):
    if limit <= 0 or limit >= total:
        return list(range(total))
    if strategy == 'first':
        return list(range(limit))
    rng = random.Random(seed)
    return sorted(rng.sample(range(total), limit))


def prediction_output_path(mode, prompt_style, alpha, count):
    effective_style = (
        'no_rag_assisted' if prompt_style == 'assisted' else 'no_rag'
    ) if mode == 'none' else (
        'target_description_assisted' if mode == 'target_description' else prompt_style
    )
    if mode == 'target_description':
        mode_tag = 'target_description_oracle'
        prompt_tag = 'assisted'
    else:
        mode_tag = mode
        prompt_tag = effective_style
    alpha_tag = f'_a{alpha:.2f}' if mode == 'hybrid' else ''
    return Path('reports') / (
        f'answer_predictions_{SPLIT}_{mode_tag}_{prompt_tag}{alpha_tag}_'
        f'n{count}_{SAMPLE_STRATEGY}_seed{SEED}.jsonl'
    )


def prepare_retrieval(mode, questions, qas, indices, alpha):
    retrieved_by_question = [[] for _ in qas]
    if mode == 'target_description':
        descriptions_path = Path(DATA_DIR) / SPLIT / 'descriptions.jsonl'
        description_rows = read_jsonl(descriptions_path)
        descriptions_by_id = {row['image_id']: row for row in description_rows}
        missing_ids = sorted({qa['image_id'] for qa in qas} - set(descriptions_by_id))
        if missing_ids:
            preview = ', '.join(missing_ids[:10])
            raise SystemExit(
                f'Missing target descriptions for {len(missing_ids)} sampled image(s): {preview}. '
                'Generate descriptions for every image in this split first.'
            )
        for position, qa in enumerate(qas):
            row = descriptions_by_id[qa['image_id']]
            retrieved_by_question[position] = [{
                'image_id': row['image_id'],
                'image_path': row.get('image_path'),
                'description': row.get('description', ''),
                'score': None,
                'evidence_source': 'target_image_description_oracle',
            }]
        return retrieved_by_question

    if mode == 'none':
        return retrieved_by_question
    if mode not in {'description', 'plip', 'hybrid'}:
        raise ValueError(f'Unsupported answer evaluation mode: {mode}')

    record_positions = {
        record['image_id']: position
        for position, record in enumerate(indices['records'])
    }
    if mode in {'plip', 'hybrid'} and indices['plip'] is None:
        raise SystemExit('PLIP index not found. Run python scripts/build_plip_index.py first.')

    matched_positions = [
        position for position, qa in enumerate(qas)
        if qa['image_id'] in record_positions
    ]
    if not matched_positions:
        raise SystemExit('No answer-evaluation questions matched the indexed images.')
    matched_questions = [questions[position] for position in matched_positions]

    description_vectors = None
    plip_vectors = None
    if mode in {'description', 'hybrid'}:
        description_vectors = embed_ollama_questions(
            matched_questions, EMBED_MODEL, OLLAMA_EMBED_BATCH_SIZE
        )
    if mode in {'plip', 'hybrid'}:
        plip_vectors = embed_plip_texts_isolated(
            matched_questions,
            model=PLIP_MODEL,
            batch_size=PLIP_TEXT_BATCH_SIZE,
            device=PLIP_DEVICE,
            threads=PLIP_NUM_THREADS,
        )

    retrieved = retrieve_top_records(
        indices,
        description_vectors,
        plip_vectors,
        mode=mode,
        alpha=alpha,
        k=TOP_K,
        batch_size=ANSWER_RETRIEVAL_BATCH_SIZE,
    )
    for position, records in zip(matched_positions, retrieved):
        retrieved_by_question[position] = records
    return retrieved_by_question


def run_evaluation(mode, alpha, summary_path):
    if mode == 'target_description' and PROMPT_STYLE != 'assisted':
        raise ValueError('target_description evaluation requires the assisted prompt.')
    if not 0.0 <= alpha <= 1.0:
        raise ValueError('alpha must be between 0 and 1')

    metadata = read_jsonl(Path(DATA_DIR) / SPLIT / 'metadata.jsonl')
    all_qas = [
        {
            'image_id': row['image_id'],
            'question': qa['question'],
            'answer': qa.get('answer', ''),
        }
        for row in metadata
        for qa in row['questions']
    ]
    if not all_qas:
        raise SystemExit('No questions found for answer evaluation.')

    selected_indices = choose_indices(
        len(all_qas), LIMIT, SAMPLE_STRATEGY, SEED
    )
    qas = [all_qas[index] for index in selected_indices]
    questions = [qa['question'] for qa in qas]
    print(
        f'{mode}: selected {len(qas)}/{len(all_qas)} questions '
        f'(strategy={SAMPLE_STRATEGY}, seed={SEED}).',
        flush=True,
    )

    indices = None
    if mode in {'description', 'plip', 'hybrid'}:
        indices = load_indices(INDEX_DIR)
    retrieved_by_question = prepare_retrieval(
        mode, questions, qas, indices, alpha
    )

    predictions_path = prediction_output_path(
        mode, PROMPT_STYLE, alpha, len(qas)
    )
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    exact_matches = []
    f1_scores = []
    yes_no_correct = 0
    yes_no_total = 0
    retrieval_hit_count = 0

    with predictions_path.open('w', encoding='utf-8') as predictions_file:
        for position, qa in enumerate(qas):
            retrieved = retrieved_by_question[position]
            if mode == 'none':
                prediction = generate_no_retrieval_response(
                    qa['question'], CHAT_MODEL, prompt_style=PROMPT_STYLE
                )
            elif mode == 'target_description':
                description = retrieved[0].get('description', '') if retrieved else ''
                prediction = generate_target_description_response(
                    qa['question'], description, CHAT_MODEL
                )
            else:
                prediction = generate_rag_response(
                    qa['question'], retrieved, CHAT_MODEL, prompt_style=PROMPT_STYLE
                )

            reference = qa['answer']
            exact = normalize(prediction) == normalize(reference)
            f1 = token_f1(prediction, reference)
            exact_matches.append(float(exact))
            f1_scores.append(f1)
            is_yes_no = answer_kind(reference) == 'yes_no'
            predicted_yes_no = extract_yes_no(prediction) if is_yes_no else None
            if is_yes_no:
                yes_no_total += 1
                yes_no_correct += int(predicted_yes_no == normalize(reference))

            if mode in {'description', 'plip', 'hybrid'}:
                retrieved_ids = [record.get('image_id') for record in retrieved]
                target_rank_top_k = next(
                    (
                        rank for rank, image_id in enumerate(retrieved_ids, start=1)
                        if image_id == qa['image_id']
                    ),
                    None,
                )
                retrieval_hit_count += int(target_rank_top_k is not None)
            else:
                target_rank_top_k = None

            predictions_file.write(json.dumps({
                'question_index': selected_indices[position],
                'sample_position': position,
                'sample_strategy': SAMPLE_STRATEGY,
                'seed': SEED,
                'image_id': qa['image_id'],
                'question': qa['question'],
                'reference_answer': reference,
                'prediction': prediction,
                'exact_match': exact,
                'token_f1': f1,
                'answer_type': 'yes_no' if is_yes_no else 'other',
                'predicted_yes_no': predicted_yes_no,
                'prompt_style': (
                    'no_rag_assisted' if mode == 'none' and PROMPT_STYLE == 'assisted'
                    else ('target_description_assisted' if mode == 'target_description' else PROMPT_STYLE)
                ),
                'retrieval_mode': mode,
                'alpha': alpha if mode == 'hybrid' else None,
                'k': TOP_K if mode in {'description', 'plip', 'hybrid'} else None,
                'evidence_source': (
                    'target_image_description_oracle' if mode == 'target_description'
                    else ('retrieval' if mode in {'description', 'plip', 'hybrid'} else 'none')
                ),
                'retrieved': [{
                    'image_id': record.get('image_id'),
                    'image_path': record.get('image_path'),
                    'score': record.get('score'),
                    'description_score': record.get('description_score'),
                    'plip_score': record.get('plip_score'),
                    'description': record.get('description', ''),
                    'evidence_source': record.get('evidence_source', 'retrieval'),
                } for record in retrieved],
                'target_rank_in_top_k': target_rank_top_k,
            }, ensure_ascii=False) + '\n')

            completed = position + 1
            if completed % 10 == 0 or completed == len(qas):
                print(f'{mode}: answered {completed}/{len(qas)} questions', flush=True)

    result = {
        'split': SPLIT,
        'n': len(qas),
        'sample_strategy': SAMPLE_STRATEGY,
        'seed': SEED,
        'mode': mode,
        'prompt_style': (
            'no_rag_assisted' if mode == 'none' and PROMPT_STYLE == 'assisted'
            else ('target_description_assisted' if mode == 'target_description' else PROMPT_STYLE)
        ),
        'chat_model': CHAT_MODEL,
        'alpha': alpha if mode == 'hybrid' else None,
        'k': TOP_K if mode in {'description', 'plip', 'hybrid'} else None,
        'exact_match': float(np.mean(exact_matches)),
        'token_f1': float(np.mean(f1_scores)),
        'yes_no_accuracy': yes_no_correct / yes_no_total if yes_no_total else None,
        'yes_no_n': yes_no_total,
        'retrieval_target_in_top_k': (
            retrieval_hit_count / len(qas)
            if mode in {'description', 'plip', 'hybrid'} else None
        ),
        'predictions': str(predictions_path),
    }
    print(json.dumps(result, indent=2))
    summary_path = Path(summary_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'Saved answer-evaluation summary: {summary_path}')


for run in MODE_RUNS:
    run_evaluation(run['mode'], run['alpha'], run['summary'])
