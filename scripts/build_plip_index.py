import json
import sys
from pathlib import Path

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import (
    INDEX_DIR,
    PLIP_DEVICE,
    PLIP_IMAGE_BATCH_SIZE,
    PLIP_MODEL,
    PLIP_NUM_THREADS,
)
from utils.pathvqa_utils import read_jsonl
from utils.plip_subprocess import embed_with_plip

index_dir = Path(INDEX_DIR)
records_path = index_dir / 'records.jsonl'
if not records_path.exists():
    raise FileNotFoundError(
        f'{records_path} is missing. Build the description index first with '
        'python scripts/build_index.py.'
    )

rows = read_jsonl(records_path)
if not rows:
    raise ValueError(f'No indexed records found in {records_path}.')

image_paths = [row['image_path'] for row in rows]
missing = [path for path in image_paths if not Path(path).is_file()]
if missing:
    raise FileNotFoundError(
        f'{len(missing)} image files referenced by records.jsonl are missing, '
        f'first missing file: {missing[0]}'
    )

plip_index_path = index_dir / 'plip_images.faiss'
plip_index_path.unlink(missing_ok=True)
settings_path = index_dir / 'settings.json'
settings = json.loads(settings_path.read_text(encoding='utf-8')) if settings_path.exists() else {}
settings.update({'plip_model': None, 'plip_built': False})
settings_path.write_text(json.dumps(settings, indent=2), encoding='utf-8')

vectors = embed_with_plip(
    image_paths,
    task='images',
    model=PLIP_MODEL,
    batch_size=PLIP_IMAGE_BATCH_SIZE,
    device=PLIP_DEVICE,
    threads=PLIP_NUM_THREADS,
)
if vectors.ndim != 2 or vectors.shape[0] != len(rows):
    raise ValueError(
        f'Unexpected PLIP embedding shape {vectors.shape}, expected '
        f'({len(rows)}, embedding_dimension).'
    )

vectors = np.asarray(vectors, dtype=np.float32)
norms = np.linalg.norm(vectors, axis=1, keepdims=True)
vectors = vectors / np.clip(norms, 1e-12, None)

index = faiss.IndexFlatIP(vectors.shape[1])
index.add(vectors)
faiss.write_index(index, str(plip_index_path))

settings.update({
    'plip_model': PLIP_MODEL,
    'plip_built': True,
    'plip_image_count': len(rows),
    'plip_embedding_dimension': int(vectors.shape[1]),
})
settings_path.write_text(json.dumps(settings, indent=2), encoding='utf-8')
print(f'PLIP index saved to {plip_index_path} ({len(rows):,} images).')
