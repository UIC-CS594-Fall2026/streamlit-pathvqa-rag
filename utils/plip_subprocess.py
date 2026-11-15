import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def embed_with_plip(values, task, model, batch_size, device, threads):
    if task not in {'images', 'texts'}:
        raise ValueError("task must be 'images' or 'texts'")
    if batch_size < 1 or threads < 1:
        raise ValueError('batch_size and threads must be positive')

    worker = ROOT / 'scripts' / 'plip_worker.py'
    with tempfile.TemporaryDirectory(prefix=f'pathvqa_plip_{task}_') as temp_dir:
        temp = Path(temp_dir)
        input_path = temp / 'input.json'
        output_path = temp / 'embeddings.npy'
        input_path.write_text(json.dumps(values, ensure_ascii=False), encoding='utf-8')

        env = os.environ.copy()
        env.update({
            'PATHVQA_PLIP_TASK': task,
            'PATHVQA_PLIP_MODEL': model,
            'PATHVQA_PLIP_INPUT': str(input_path),
            'PATHVQA_PLIP_OUTPUT': str(output_path),
            'PATHVQA_PLIP_BATCH_SIZE': str(batch_size),
            'PATHVQA_PLIP_DEVICE': device,
            'PATHVQA_PLIP_THREADS': str(threads),
            'OMP_NUM_THREADS': str(threads),
            'MKL_NUM_THREADS': str(threads),
            'OPENBLAS_NUM_THREADS': str(threads),
        })
        print(f'Generating PLIP {task} embeddings in an isolated process...', flush=True)
        subprocess.run(
            [sys.executable, '-u', str(worker)],
            cwd=str(ROOT),
            env=env,
            check=True,
        )
        if not output_path.exists():
            raise RuntimeError('PLIP subprocess finished without creating its embedding file.')
        vectors = np.load(output_path, allow_pickle=False)

    return np.asarray(vectors, dtype=np.float32)
