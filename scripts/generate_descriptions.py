import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DATA_DIR, SPLITS, VISION_MODEL
from utils.pathvqa_utils import generate_descriptions

for split in SPLITS:
    split_dir = Path(DATA_DIR) / split
    metadata = split_dir / 'metadata.jsonl'
    output = split_dir / 'descriptions.jsonl'
    generate_descriptions(metadata, output, VISION_MODEL)
    print(f'{split}: descriptions saved to {output}')
