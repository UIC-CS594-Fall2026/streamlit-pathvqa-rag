import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import (
    DATA_DIR,
    EMBED_MODEL,
    INDEX_DIR,
    OLLAMA_EMBED_BATCH_SIZE,
    PLIP_DEVICE,
    PLIP_MODEL,
    PLIP_NUM_THREADS,
    PLIP_TEXT_BATCH_SIZE,
    RETRIEVAL_BATCH_SIZE,
)
from utils.evaluation_utils import (
    aligned_index_scores,
    embed_ollama_questions,
    embed_plip_texts_isolated,
    target_ranks,
    top_indices,
)
from utils.pathvqa_utils import read_jsonl
from utils.query_utils import load_indices

RUNS = [
    {
        'split': 'validation',
        'alphas': (0.0, 0.25, 0.5, 0.75, 1.0),
        'output': 'reports/validation_retrieval.json',
        'examples': 'reports/validation_retrieval_examples.jsonl',
    },
    {
        'split': 'test',
        'alphas': (0.5,),
        'output': 'reports/final_test_retrieval.json',
        'examples': None,
    },
]
EXAMPLES_LIMIT = 100
EXAMPLES_K = 5
EXAMPLES_ALPHA = 0.5


def metric_summary(ranks):
    ranks = np.asarray(ranks, dtype=np.int32)
    if not len(ranks):
        return {
            'n': 0,
            'recall@1': 0.0,
            'recall@5': 0.0,
            'recall@10': 0.0,
            'mrr': 0.0,
            'median_rank': None,
        }
    return {
        'n': len(ranks),
        'recall@1': float(np.mean(ranks <= 1)),
        'recall@5': float(np.mean(ranks <= 5)),
        'recall@10': float(np.mean(ranks <= 10)),
        'mrr': float(np.mean(1.0 / ranks)),
        'median_rank': float(np.median(ranks)),
    }


def top_records(records, scores, row, k, description_scores=None, plip_scores=None):
    candidates = top_indices(scores[row:row + 1], k)[0]
    results = []
    for candidate in candidates:
        record = records[candidate]
        results.append({
            'image_id': record.get('image_id'),
            'image_path': record.get('image_path'),
            'description': record.get('description', ''),
            'score': float(scores[row, candidate]),
            'description_score': (
                None if description_scores is None
                else float(description_scores[row, candidate])
            ),
            'plip_score': (
                None if plip_scores is None
                else float(plip_scores[row, candidate])
            ),
        })
    return results


def run_evaluation(split, alphas, output_path, examples_path=None):
    if not alphas or any(not 0.0 <= alpha <= 1.0 for alpha in alphas):
        raise ValueError('Every hybrid weight must be between 0 and 1.')

    metadata = read_jsonl(Path(DATA_DIR) / split / 'metadata.jsonl')
    all_questions = [
        {
            'image_id': row['image_id'],
            'question': qa['question'],
            'answer': qa.get('answer', ''),
        }
        for row in metadata
        for qa in row['questions']
    ]

    indices = load_indices(INDEX_DIR)
    records = indices['records']
    record_positions = {record['image_id']: i for i, record in enumerate(records)}
    questions_and_targets = [
        qa for qa in all_questions if qa['image_id'] in record_positions
    ]
    unmatched_questions = len(all_questions) - len(questions_and_targets)
    if not questions_and_targets:
        raise SystemExit('No evaluation questions matched the indexed images.')

    targets = np.asarray(
        [record_positions[qa['image_id']] for qa in questions_and_targets],
        dtype=np.int64,
    )
    questions = [qa['question'] for qa in questions_and_targets]

    print(
        f'Evaluating {len(questions):,} {split} questions against '
        f'{len(records):,} indexed images.',
        flush=True,
    )
    description_vectors = embed_ollama_questions(
        questions, EMBED_MODEL, OLLAMA_EMBED_BATCH_SIZE
    )
    plip_vectors = None
    if indices['plip'] is not None:
        plip_vectors = embed_plip_texts_isolated(
            questions,
            model=PLIP_MODEL,
            batch_size=PLIP_TEXT_BATCH_SIZE,
            device=PLIP_DEVICE,
            threads=PLIP_NUM_THREADS,
        )
    else:
        print('PLIP index not found, PLIP and hybrid metrics will be skipped.', flush=True)

    rank_lists = {'description': []}
    if plip_vectors is not None:
        rank_lists['plip'] = []
        for alpha in alphas:
            rank_lists[f'hybrid_alpha_{alpha:.2f}'] = []

    examples_file = None
    if examples_path:
        examples_path = Path(examples_path)
        examples_path.parent.mkdir(parents=True, exist_ok=True)
        examples_file = examples_path.open('w', encoding='utf-8')

    try:
        for start in range(0, len(questions), RETRIEVAL_BATCH_SIZE):
            stop = min(start + RETRIEVAL_BATCH_SIZE, len(questions))
            description_scores = aligned_index_scores(
                indices['description'], description_vectors[start:stop]
            )
            targets_batch = targets[start:stop]
            description_ranks = target_ranks(description_scores, targets_batch)
            rank_lists['description'].extend(description_ranks.tolist())

            plip_scores = None
            plip_ranks = None
            if plip_vectors is not None:
                plip_scores = aligned_index_scores(
                    indices['plip'], plip_vectors[start:stop]
                )
                plip_ranks = target_ranks(plip_scores, targets_batch)
                rank_lists['plip'].extend(plip_ranks.tolist())

                for alpha in alphas:
                    combined = alpha * description_scores + (1.0 - alpha) * plip_scores
                    rank_lists[f'hybrid_alpha_{alpha:.2f}'].extend(
                        target_ranks(combined, targets_batch).tolist()
                    )

            if examples_file and start < EXAMPLES_LIMIT:
                export_stop = min(stop, EXAMPLES_LIMIT)
                for local_row, global_row in enumerate(range(start, export_stop)):
                    target_record = records[int(targets[global_row])]
                    example = {
                        'split': split,
                        'question_index': global_row,
                        'question': questions_and_targets[global_row]['question'],
                        'reference_answer': questions_and_targets[global_row]['answer'],
                        'target_image_id': questions_and_targets[global_row]['image_id'],
                        'target_image_path': target_record.get('image_path'),
                        'target_description': target_record.get('description', ''),
                        'target_ranks': {
                            'description': int(description_ranks[local_row])
                        },
                        'top': {
                            'description': top_records(
                                records,
                                description_scores,
                                local_row,
                                EXAMPLES_K,
                                description_scores=description_scores,
                            )
                        },
                    }
                    if plip_scores is not None:
                        example['target_ranks']['plip'] = int(plip_ranks[local_row])
                        example['top']['plip'] = top_records(
                            records,
                            plip_scores,
                            local_row,
                            EXAMPLES_K,
                            plip_scores=plip_scores,
                        )
                        hybrid_scores = (
                            EXAMPLES_ALPHA * description_scores
                            + (1.0 - EXAMPLES_ALPHA) * plip_scores
                        )
                        hybrid_ranks = target_ranks(hybrid_scores, targets_batch)
                        key = f'hybrid_alpha_{EXAMPLES_ALPHA:.2f}'
                        example['target_ranks'][key] = int(hybrid_ranks[local_row])
                        example['top'][key] = top_records(
                            records,
                            hybrid_scores,
                            local_row,
                            EXAMPLES_K,
                            description_scores=description_scores,
                            plip_scores=plip_scores,
                        )
                    examples_file.write(json.dumps(example, ensure_ascii=False) + '\n')
            print(f'Ranked {stop}/{len(questions)} questions', flush=True)
    finally:
        if examples_file:
            examples_file.close()

    results = {
        'split': split,
        'n': len(questions_and_targets),
        'unmatched_questions_excluded': unmatched_questions,
        'candidate_images': len(records),
        'models': {
            'ollama_embedding': EMBED_MODEL,
            'plip': PLIP_MODEL if plip_vectors is not None else None,
        },
        'retrieval': {
            key: metric_summary(value) for key, value in rank_lists.items()
        },
        'alpha_sweep': [
            {
                'alpha_description': alpha,
                'alpha_plip': 1.0 - alpha,
                'metrics': metric_summary(rank_lists[f'hybrid_alpha_{alpha:.2f}']),
            }
            for alpha in alphas
            if f'hybrid_alpha_{alpha:.2f}' in rank_lists
        ],
        'examples': None if not examples_path else {
            'path': str(examples_path),
            'count': min(len(questions_and_targets), EXAMPLES_LIMIT),
            'top_k': EXAMPLES_K,
            'hybrid_alpha': EXAMPLES_ALPHA if plip_vectors is not None else None,
        },
    }

    print(json.dumps(results, indent=2))
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results, indent=2), encoding='utf-8')
        print(f'Saved retrieval summary: {output_path}')


for run in RUNS:
    run_evaluation(
        split=run['split'],
        alphas=run['alphas'],
        output_path=run['output'],
        examples_path=run['examples'],
    )
