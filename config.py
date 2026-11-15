import os

from dotenv import load_dotenv

load_dotenv()

# Modify these in your .env
OLLAMA_HOST = os.getenv('OLLAMA_HOST', 'http://localhost:11434')
VISION_MODEL = os.getenv('OLLAMA_VISION_MODEL', 'gemma3:4b')
CHAT_MODEL = os.getenv('OLLAMA_CHAT_MODEL', 'gemma3:4b')
EMBED_MODEL = os.getenv('OLLAMA_EMBED_MODEL', 'mxbai-embed-large:latest')
PLIP_MODEL = os.getenv('PLIP_MODEL', 'vinid/plip')
DATA_DIR = os.getenv('DATA_DIR', 'data/pathvqa')
INDEX_DIR = os.getenv('INDEX_DIR', 'data/index')

# Don't change these
DATASET_NAME = 'flaviagiammarino/path-vqa'
SPLITS = ('train', 'validation', 'test')

# You probably don't need to touch these
OLLAMA_EMBED_BATCH_SIZE = 32
PLIP_IMAGE_BATCH_SIZE = 8
PLIP_TEXT_BATCH_SIZE = 32
PLIP_DEVICE = 'auto' # `auto`, `cuda`, `mps`, or `cpu`. Auto tries those three in order
PLIP_NUM_THREADS = 1
RETRIEVAL_BATCH_SIZE = 64
ANSWER_RETRIEVAL_BATCH_SIZE = 32
