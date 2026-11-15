import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DATA_DIR, EMBED_MODEL, INDEX_DIR, OLLAMA_EMBED_BATCH_SIZE, SPLITS
from utils.pathvqa_utils import build_indices

files = [Path(DATA_DIR) / split / 'descriptions.jsonl' for split in SPLITS]
count = build_indices(files, INDEX_DIR, EMBED_MODEL, batch_size=OLLAMA_EMBED_BATCH_SIZE)
print(f'Built description index for {count:,} pathology images at {INDEX_DIR}')
