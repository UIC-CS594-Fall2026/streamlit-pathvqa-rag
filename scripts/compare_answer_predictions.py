import json
import re
from pathlib import Path

import numpy as np


def read_jsonl(path):
    path = Path(path)
    text = path.read_text(encoding='utf-8')

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, list):
        if not all(isinstance(item, dict) for item in parsed):
            raise ValueError(f'Expected objects in prediction file: {path}')
        return parsed

    rows = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise TypeError(
                f'Expected a JSON object in {path} on line {line_number}'
            )
        rows.append(item)
    return rows


def normalize(text):
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9 ]', ' ', str(text).lower())).strip()

def bootstrap_ci(values, *, seed=42, n_boot=4000):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return None
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]

def bootstrap_cluster_ci(values, cluster_ids, *, seed=42, n_boot=4000):
    values = np.asarray(values, dtype=float)
    cluster_ids = np.asarray(cluster_ids, dtype=object)
    if len(values) == 0:
        return None
    if len(values) != len(cluster_ids):
        raise ValueError('values and cluster_ids must have the same length')

    unique_clusters = list(dict.fromkeys(cluster_ids.tolist()))
    grouped = {
        cluster: values[cluster_ids == cluster]
        for cluster in unique_clusters
    }
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sampled_clusters = rng.choice(unique_clusters, size=len(unique_clusters), replace=True)
        sampled_values = np.concatenate([grouped[c] for c in sampled_clusters])
        means[b] = sampled_values.mean()
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]

def main():
    inputs = {
        'none': 'reports/answer_predictions_test_none_no_rag_assisted_n500_random_seed2026.jsonl',
        'hybrid': 'reports/answer_predictions_test_hybrid_assisted_a0.50_n500_random_seed2026.jsonl',
        'oracle': 'reports/answer_predictions_test_target_description_oracle_assisted_n500_random_seed2026.jsonl',
    }
    baseline_label = 'none'
    output_path = Path('reports/final_test_answer_comparison.json')

    datasets = {}
    for label, path in inputs.items():
        rows = read_jsonl(path)
        by_question = {int(row['question_index']): row for row in rows}
        if len(by_question) != len(rows):
            raise SystemExit(f"Duplicate question_index values in {path}")
        datasets[label] = by_question

    if baseline_label not in datasets:
        raise ValueError(f'Baseline label {baseline_label!r} not among inputs.')

    shared = set.intersection(*(set(rows) for rows in datasets.values()))
    if not shared:
        raise SystemExit('Input files have no shared question_index values.')
    all_sets_equal = all(set(rows) == shared for rows in datasets.values())
    result = {
        'n_shared': len(shared),
        'identical_question_sets': all_sets_equal,
        'baseline': baseline_label,
        'methods': {},
    }

    for label, rows in datasets.items():
        sample = [rows[i] for i in sorted(shared)]
        yes_no = [row for row in sample if row.get('answer_type') == 'yes_no']
        yes_no_correct = [
            int(row.get('predicted_yes_no') == normalize(row.get('reference_answer', '')))
            for row in yes_no
        ]
        is_no_retrieval = all(
            row.get('retrieval_mode') not in {'description', 'plip', 'hybrid'}
            for row in sample
        )
        result['methods'][label] = {
            'n': len(sample),
            'exact_match': float(np.mean([bool(row.get('exact_match')) for row in sample])),
            'token_f1': float(np.mean([float(row.get('token_f1', 0.0)) for row in sample])),
            'yes_no_n': len(yes_no),
            'yes_no_accuracy': float(np.mean(yes_no_correct)) if yes_no else None,
            'retrieval_target_in_top_k': (
                None if is_no_retrieval else
                float(np.mean([row.get('target_rank_in_top_k') is not None for row in sample]))
            ),
        }

    base_rows = datasets[baseline_label]
    result['paired_deltas_vs_baseline'] = {}
    for label, rows in datasets.items():
        if label == baseline_label:
            continue
        common = sorted(shared)

        def summarize_deltas(deltas, cluster_ids):
            return {
                'mean_delta': float(np.mean(deltas)) if deltas else None,
                'question_bootstrap_95pct_ci': bootstrap_ci(deltas),
                'image_cluster_bootstrap_95pct_ci': bootstrap_cluster_ci(deltas, cluster_ids),
                'improved_questions': int(sum(delta > 0 for delta in deltas)),
                'worse_questions': int(sum(delta < 0 for delta in deltas)),
                'tied_questions': int(sum(delta == 0 for delta in deltas)),
                'n_questions': len(deltas),
                'n_unique_images': len(set(cluster_ids)),
            }

        f1_deltas = [
            float(rows[i].get('token_f1', 0.0)) - float(base_rows[i].get('token_f1', 0.0))
            for i in common
        ]
        em_deltas = [
            float(bool(rows[i].get('exact_match'))) - float(bool(base_rows[i].get('exact_match')))
            for i in common
        ]
        image_clusters = [rows[i].get('image_id', str(i)) for i in common]
        yes_no_common = [
            i for i in common
            if rows[i].get('answer_type') == 'yes_no'
            and base_rows[i].get('answer_type') == 'yes_no'
        ]
        yes_no_deltas = [
            float(rows[i].get('predicted_yes_no') == normalize(rows[i].get('reference_answer', '')))
            - float(base_rows[i].get('predicted_yes_no') == normalize(base_rows[i].get('reference_answer', '')))
            for i in yes_no_common
        ]
        yes_no_clusters = [rows[i].get('image_id', str(i)) for i in yes_no_common]
        result['paired_deltas_vs_baseline'][label] = {
            'token_f1': summarize_deltas(f1_deltas, image_clusters),
            'exact_match': summarize_deltas(em_deltas, image_clusters),
            'yes_no_accuracy': summarize_deltas(yes_no_deltas, yes_no_clusters),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    print(f'Saved comparison: {output_path}')

if __name__ == '__main__':
    main()
