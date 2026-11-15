import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import PLIP_MODEL
from utils.plip_utils import PLIPEncoder


def main():
    task = os.environ.get('PATHVQA_PLIP_TASK')
    input_path = Path(os.environ['PATHVQA_PLIP_INPUT'])
    output_path = Path(os.environ['PATHVQA_PLIP_OUTPUT'])
    batch_size = int(os.environ['PATHVQA_PLIP_BATCH_SIZE'])
    device = os.environ['PATHVQA_PLIP_DEVICE']
    threads = int(os.environ['PATHVQA_PLIP_THREADS'])
    model = os.environ.get('PATHVQA_PLIP_MODEL', PLIP_MODEL)

    values = json.loads(input_path.read_text(encoding='utf-8'))
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise ValueError('PLIP worker input must be a JSON list of strings.')

    encoder = PLIPEncoder(model, device=device, num_threads=threads)
    if task == 'images':
        vectors = encoder.encode_images(values, batch_size=batch_size)
    elif task == 'texts':
        vectors = encoder.encode_text(values, batch_size=batch_size)
    else:
        raise ValueError(f'Unsupported PLIP worker task: {task!r}')

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, np.asarray(vectors, dtype=np.float32), allow_pickle=False)
    print(f'Saved PLIP {task} embeddings: {vectors.shape}', flush=True)


if __name__ == '__main__':
    main()
