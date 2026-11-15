from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def unit(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def embed_ollama_questions(questions: list[str], model: str, batch_size: int) -> np.ndarray:
    from utils.ollama_utils import check_ollama_connection, get_embeddings

    if not questions:
        raise ValueError('Cannot embed an empty question list')
    if batch_size < 1:
        raise ValueError('batch_size must be positive')

    check_ollama_connection(model)
    chunks = []
    for start in range(0, len(questions), batch_size):
        batch = questions[start:start + batch_size]
        chunks.append(get_embeddings(batch, model))
        print(
            f'Ollama question embeddings: {min(start + len(batch), len(questions))}/{len(questions)}',
            flush=True,
        )
    return unit(np.concatenate(chunks, axis=0))


def get_available_plip_devices() -> list[str]:
    helper = ROOT / 'scripts' / 'detect_plip_devices.py'
    env = os.environ.copy()
    env['OMP_NUM_THREADS'] = '1'
    env['MKL_NUM_THREADS'] = '1'
    env['OPENBLAS_NUM_THREADS'] = '1'
    try:
        completed = subprocess.run(
            [sys.executable, str(helper)],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        devices = json.loads(completed.stdout.strip().splitlines()[-1])
        if not isinstance(devices, list) or 'auto' not in devices or 'cpu' not in devices:
            raise ValueError('The device detection helper returned an invalid device list.')
        return devices
    except Exception as e:
        print(f'Could not detect PLIP accelerators: {e}', flush=True)
        return ['auto', 'cpu']


def embed_plip_texts_isolated(
    questions: list[str], model: str, batch_size: int, device: str, threads: int
) -> np.ndarray:
    from utils.plip_subprocess import embed_with_plip

    if not questions:
        raise ValueError('Cannot embed an empty question list')
    return unit(embed_with_plip(
        questions,
        task='texts',
        model=model,
        batch_size=batch_size,
        device=device,
        threads=threads,
    ))


def aligned_index_scores(index, query_vectors: np.ndarray) -> np.ndarray:
    query_vectors = np.asarray(query_vectors, dtype=np.float32)
    if query_vectors.ndim == 1:
        query_vectors = query_vectors.reshape(1, -1)
    count = int(index.ntotal)
    ranked_scores, ranked_ids = index.search(query_vectors, count)
    scores_by_id = np.empty_like(ranked_scores, dtype=np.float32)
    row_ids = np.arange(len(query_vectors))[:, None]
    scores_by_id[row_ids, ranked_ids] = ranked_scores
    return scores_by_id

def target_ranks(scores: np.ndarray, targets: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.int64)
    rows = np.arange(len(targets))
    target_scores = scores[rows, targets]
    greater = np.sum(scores > target_scores[:, None], axis=1)
    columns = np.arange(scores.shape[1])[None, :]
    tied_before = np.sum(
        (scores == target_scores[:, None]) & (columns < targets[:, None]), axis=1
    )
    return (greater + tied_before + 1).astype(np.int32)

def top_indices(scores: np.ndarray, k: int) -> list[list[int]]:
    output: list[list[int]] = []
    k = max(1, min(int(k), scores.shape[1]))
    for row in scores:
        candidates = np.argpartition(-row, k - 1)[:k]
        order = np.lexsort((candidates, -row[candidates]))
        output.append([int(x) for x in candidates[order]])
    return output

def retrieve_top_records(
    indices: dict,
    description_vectors: np.ndarray | None,
    plip_vectors: np.ndarray | None,
    *,
    mode: str,
    alpha: float,
    k: int,
    batch_size: int = 32,
) -> list[list[dict]]:
    if mode not in {'description', 'plip', 'hybrid'}:
        raise ValueError(f"Unsupported retrieval mode: {mode}")
    if mode in {'description', 'hybrid'} and description_vectors is None:
        raise ValueError('Description query embeddings are required for this mode')
    if mode in {'plip', 'hybrid'} and plip_vectors is None:
        raise ValueError('PLIP query embeddings are required for this mode')

    records = indices['records']
    batches: list[list[dict]] = []
    for start in range(0, len(description_vectors if description_vectors is not None else plip_vectors), batch_size):
        stop = min(start + batch_size, len(description_vectors if description_vectors is not None else plip_vectors))
        desc_scores = (
            aligned_index_scores(indices['description'], description_vectors[start:stop])
            if mode in {'description', 'hybrid'} else None
        )
        plip_scores = (
            aligned_index_scores(indices['plip'], plip_vectors[start:stop])
            if mode in {'plip', 'hybrid'} else None
        )
        if mode == 'description':
            combined = desc_scores
        elif mode == 'plip':
            combined = plip_scores
        else:
            combined = alpha * desc_scores + (1.0 - alpha) * plip_scores

        for row, candidate_ids in enumerate(top_indices(combined, k)):
            result_row = []
            for candidate in candidate_ids:
                record = dict(records[candidate])
                record['score'] = float(combined[row, candidate])
                record['description_score'] = (
                    None if desc_scores is None else float(desc_scores[row, candidate])
                )
                record['plip_score'] = (
                    None if plip_scores is None else float(plip_scores[row, candidate])
                )
                result_row.append(record)
            batches.append(result_row)
    return batches
