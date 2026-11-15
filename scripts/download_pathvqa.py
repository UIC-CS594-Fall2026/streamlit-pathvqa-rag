import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DATA_DIR, SPLITS
from utils.pathvqa_utils import download_split, read_jsonl

for split in SPLITS:
    metadata = download_split(split, DATA_DIR)
    records = read_jsonl(metadata)
    qa_count = sum(len(row['questions']) for row in records)
    print(f'{split}: {len(records):,} images, {qa_count:,} Q/A pairs -> {metadata}')
