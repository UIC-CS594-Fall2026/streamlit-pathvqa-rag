import json
from pathlib import Path

import faiss
import numpy as np

from config import PLIP_MODEL
from utils.evaluation_utils import embed_plip_texts_isolated
from utils.ollama_utils import get_query_embedding


def load_indices(index_dir):
    index_dir = Path(index_dir)
    required = [index_dir / 'descriptions.faiss', index_dir / 'records.jsonl']
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            'Missing index files: ' + ', '.join(missing) + '. Run scripts/build_index.py first.'
        )

    with (index_dir / 'records.jsonl').open(encoding='utf-8') as file:
        records = [json.loads(line) for line in file if line.strip()]
    indices = {
        'records': records,
        'description': faiss.read_index(str(index_dir / 'descriptions.faiss')),
        'plip': None,
    }
    plip_path = index_dir / 'plip_images.faiss'
    if plip_path.exists():
        indices['plip'] = faiss.read_index(str(plip_path))

    if indices['description'].ntotal != len(records):
        raise ValueError('Description index and records.jsonl have different row counts.')
    if indices['plip'] is not None and indices['plip'].ntotal != len(records):
        raise ValueError('PLIP index and records.jsonl have different row counts.')
    return indices

def _unit(vector):
    vector = np.asarray(vector, dtype=np.float32).reshape(1, -1)
    return vector / np.clip(np.linalg.norm(vector, axis=1, keepdims=True), 1e-12, None)

def query_multiple_indices(
    indices, query_text, embed_model, k=5, mode='description', alpha=0.5,
    plip_model=PLIP_MODEL, plip_device='auto', plip_threads=1,
):
    if mode not in {'description', 'plip', 'hybrid'}:
        raise ValueError(f"Unknown retrieval mode: {mode}")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError('alpha must be between 0 and 1')
    if k < 1:
        raise ValueError('k must be >= 1')

    records = indices['records']
    count = len(records)
    if not count:
        return []

    desc_scores = None
    if mode in {'description', 'hybrid'}:
        query_embedding = _unit(get_query_embedding(query_text, embed_model)[0])
        ranked_scores, ranked_ids = indices['description'].search(query_embedding, count)

        desc_scores = np.empty(count, dtype=np.float32)
        desc_scores[ranked_ids[0]] = ranked_scores[0]

    plip_scores = None
    if mode in {'plip', 'hybrid'}:
        if indices['plip'] is None:
            raise RuntimeError(
                'The PLIP index is missing. Build it with scripts/build_plip_index.py first.'
            )

        plip_query = embed_plip_texts_isolated(
            [query_text], model=plip_model, batch_size=1,
            device=plip_device, threads=plip_threads,
        )
        plip_query = _unit(plip_query[0])
        ranked_scores, ranked_ids = indices['plip'].search(plip_query, count)
        plip_scores = np.empty(count, dtype=np.float32)
        plip_scores[ranked_ids[0]] = ranked_scores[0]

    if mode == 'description':
        combined = desc_scores
    elif mode == 'plip':
        combined = plip_scores
    else:
        combined = alpha * desc_scores + (1.0 - alpha) * plip_scores

    order = np.argsort(-combined)[:max(1, min(k, count))]
    results = []
    for idx in order:
        record = dict(records[int(idx)])
        record.update({
            'score': float(combined[idx]),
            'description_score': None if desc_scores is None else float(desc_scores[idx]),
            'plip_score': None if plip_scores is None else float(plip_scores[idx]),
        })
        results.append(record)
    return results
