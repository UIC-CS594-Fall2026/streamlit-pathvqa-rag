import hashlib
import json
import shutil
from pathlib import Path

import faiss
import numpy as np

from config import DATASET_NAME
from utils.ollama_utils import (
    check_ollama_connection,
    generate_image_description,
)


def image_hash(image):
    image = image.convert('RGB')
    digest = hashlib.sha256()
    digest.update(str(image.size).encode('utf-8'))
    digest.update(image.tobytes())
    return digest.hexdigest()[:24]

def download_split(split, output_dir):
    from datasets import load_dataset

    output_dir = Path(output_dir)
    split_dir = output_dir / split
    dataset = load_dataset(DATASET_NAME, split=split)
    if split_dir.exists():
        shutil.rmtree(split_dir)
    image_dir = split_dir / 'images'
    image_dir.mkdir(parents=True, exist_ok=True)

    records = {}
    for row in dataset:
        image = row['image'].convert('RGB')
        image_id = image_hash(image)
        if image_id not in records:
            image_path = image_dir / f"{image_id}.jpg"
            image.save(image_path, format='JPEG', quality=95)
            records[image_id] = {
                'image_id': image_id,
                'split': split,
                'image_path': str(image_path),
                'questions': [],
            }

        qa = {'question': str(row['question']).strip(), 'answer': str(row['answer']).strip()}
        if qa not in records[image_id]['questions']:
            records[image_id]['questions'].append(qa)

    metadata_path = split_dir / 'metadata.jsonl'
    with metadata_path.open('w', encoding='utf-8') as file:
        for record in records.values():
            file.write(json.dumps(record, ensure_ascii=False) + '\n')
    return metadata_path

def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(encoding='utf-8') as file:
        return [json.loads(line) for line in file if line.strip()]

def generate_descriptions(metadata_path, output_path, vision_model):
    check_ollama_connection(vision_model)
    rows = read_jsonl(metadata_path)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', encoding='utf-8') as file:
        for i, row in enumerate(rows, start=1):
            description = generate_image_description(row['image_path'], vision_model)
            result = {
                'image_id': row['image_id'],
                'split': row['split'],
                'image_path': row['image_path'],
                **description,
            }
            file.write(json.dumps(result, ensure_ascii=False) + '\n')
            print(f"Described {i}/{len(rows)}: {row['image_id']}")

def _normalize(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)

def build_indices(description_files, output_dir, embed_model, ollama_client=None, batch_size=32):
    from utils.ollama_utils import client as default_ollama_client

    rows = []
    seen = set()
    for filename in description_files:
        for row in read_jsonl(filename):
            if row['image_id'] not in seen:
                rows.append(row)
                seen.add(row['image_id'])
    if not rows:
        expected = ', '.join(str(Path(f)) for f in description_files)
        raise ValueError(
            'No generated descriptions were found. This usually means the description-generation '
            'step did not complete. Start Ollama, install the configured vision model, run '
            '`python scripts/generate_descriptions.py`, '
            f"then retry. Checked: {expected}"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ollama_client = ollama_client or default_ollama_client
    check_ollama_connection(embed_model, ollama_client=ollama_client)
    for name in ('descriptions.faiss', 'plip_images.faiss', 'records.jsonl', 'settings.json'):
        (output_dir / name).unlink(missing_ok=True)

    texts = [row['description'] for row in rows]
    vectors = []
    for start in range(0, len(texts), batch_size):
        response = ollama_client.embed(model=embed_model, input=texts[start:start + batch_size])
        batch_vectors = getattr(response, 'embeddings', None)
        if batch_vectors is None and isinstance(response, dict):
            batch_vectors = response.get('embeddings')
        if batch_vectors is None:
            raise RuntimeError('Ollama returned no description embeddings.')
        vectors.extend(batch_vectors)
    vectors = _normalize(vectors)

    description_index = faiss.IndexFlatIP(vectors.shape[1])
    description_index.add(vectors)
    faiss.write_index(description_index, str(output_dir / 'descriptions.faiss'))

    with (output_dir / 'records.jsonl').open('w', encoding='utf-8') as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + '\n')

    plip_path = output_dir / 'plip_images.faiss'
    plip_path.unlink(missing_ok=True)
    settings = {
        'embed_model': embed_model,
        'plip_model': None,
        'plip_built': False,
        'description_count': len(rows),
    }
    (output_dir / 'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')

    return len(rows)
