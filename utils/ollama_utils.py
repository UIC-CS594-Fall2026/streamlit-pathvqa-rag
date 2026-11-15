import json
import re

import numpy as np
import ollama

from config import OLLAMA_HOST

client = ollama.Client(host=OLLAMA_HOST)

DESCRIPTION_PROMPT = """Describe this pathology teaching image for semantic retrieval.
Only report details that are visually supported. Do not infer patient history or make a
clinical diagnosis. Focus on tissue/specimen type if recognizable, stain and colors,
architecture, cell populations, nuclei/cytoplasm, glands/epithelium, vessels, inflammation,
necrosis, deposits, and visible labels. State uncertainty instead of guessing. Return a compact
structured description suitable for searching pathology educational material.
"""

DESCRIPTION_SCHEMA = {
    'type': 'object',
    'properties': {
        'summary': {'type': 'string'},
        'observations': {'type': 'array', 'items': {'type': 'string'}},
        'uncertainties': {'type': 'array', 'items': {'type': 'string'}},
    },
    'required': ['summary', 'observations', 'uncertainties'],
}

def _field(value, name, default=None):
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)

def check_ollama_connection(required_model=None, ollama_client=None):
    active_client = ollama_client or client
    try:
        response = active_client.list()
    except Exception as e:
        raise RuntimeError(
            f"Cannot connect to Ollama at {OLLAMA_HOST}. Start the Ollama app or run "
            '`ollama serve` in a separate terminal, then verify with `ollama list`.'
        ) from e

    models = _field(response, 'models', []) or []
    names = []
    for model in models:
        name = _field(model, 'model') or _field(model, 'name')
        if name:
            names.append(str(name))

    if required_model and required_model not in names:
        raise RuntimeError(
            f"Ollama is running at {OLLAMA_HOST}, but model `{required_model}` is not installed. "
            f"Install it with `ollama pull {required_model}`. Installed models: "
            f"{', '.join(names) if names else '(none)'}."
        )
    return names

def get_ollama_models():
    try:
        response = client.list()
        models = _field(response, 'models', []) or []
        names = []
        for model in models:
            name = _field(model, 'model') or _field(model, 'name')
            details = _field(model, 'details', {}) or {}
            family = str(_field(details, 'family', '')).lower()
            if not name:
                continue
            if 'embed' in name.lower() or family in {'bert', 'sentence-transformer'}:
                continue
            names.append(name)
        return sorted(set(names))
    except Exception:
        return []

def get_embeddings(texts, embed_model):
    response = client.embed(model=embed_model, input=texts)
    embeddings = _field(response, 'embeddings')
    if embeddings is None:
        raise RuntimeError('Ollama returned no embeddings. Check the embedding model name.')
    return np.asarray(embeddings, dtype=np.float32)

def get_query_embedding(query_text, embed_model):
    return get_embeddings(query_text, embed_model)

def _message_content(response):
    message = _field(response, 'message', {}) or {}
    return _field(message, 'content', '')

def generate_image_description(image_path, vision_model):
    response = client.chat(
        model=vision_model,
        messages=[{
            'role': 'user',
            'content': DESCRIPTION_PROMPT + ' Return JSON matching the requested schema.',
            'images': [str(image_path)],
        }],
        format=DESCRIPTION_SCHEMA,
        options={'temperature': 0.0},
    )
    raw = _message_content(response)
    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find('{'), raw.rfind('}')
        if start < 0 or end <= start:
            raise ValueError(f"Vision model did not return valid JSON: {raw[:300]}")
        result = json.loads(raw[start:end + 1])

    summary = str(result.get('summary', '')).strip()
    observations = [str(x).strip() for x in result.get('observations', []) if str(x).strip()]
    uncertainties = [str(x).strip() for x in result.get('uncertainties', []) if str(x).strip()]
    description = ' '.join([summary, *observations]).strip()
    if not description:
        raise ValueError('Vision model returned an empty description.')
    return {
        'summary': summary,
        'observations': observations,
        'uncertainties': uncertainties,
        'description': description,
    }

def get_conversational_response(query_text):
    text = re.sub(r'[^a-z0-9 ]+', ' ', str(query_text).lower()).strip()
    text = re.sub(r'\s+', ' ', text)
    greetings = {
        'hi', 'hello', 'hey', 'hi there', 'hello there', 'hey there',
        'good morning', 'good afternoon', 'good evening', 'howdy',
    }
    thanks = {
        'thanks', 'thank you', 'thanks a lot', 'thank you very much',
        'much appreciated',
    }
    farewells = {'bye', 'goodbye', 'see you', 'see you later'}
    help_requests = {
        'help', 'what can you do', 'how do i use this',
        'how does this work', 'what is this app',
    }

    if text in greetings:
        return 'Hi! Ask me a question about a pathology image or finding, and I will search the PathVQA descriptions.'
    if text in {'how are you', 'how are you doing', 'what s up', 'whats up'}:
        return 'I am doing well, thanks. I can help you search pathology images and answer educational questions about their descriptions.'
    if text in thanks:
        return 'You are welcome! Ask another pathology question whenever you are ready.'
    if text in farewells:
        return 'Goodbye!'
    if text in help_requests:
        return 'You can ask a question about pathology images or findings. I will search the image-description index and use the selected retrieval method to find relevant examples.'
    return None

def generate_rag_response(query_text, retrieved_records, llm_model, prompt_style='strict'):
    if prompt_style not in {'strict', 'assisted'}:
        raise ValueError("prompt_style must be 'strict' or 'assisted'")

    evidence = []
    for i, record in enumerate(retrieved_records, start=1):
        evidence.append(
            f"Evidence {i} (image ID: {record.get('image_id', 'unknown')}, "
            f"retrieval score: {record.get('score', float('nan')):.4f}):\n"
            f"{record.get('description', '')}"
        )
    context = '\n\n'.join(evidence) or 'No evidence was retrieved.'

    answer_format = (
        'Give the shortest answer that addresses the question, preferably a short phrase. '
        "For yes/no questions, begin with exactly 'Yes' or 'No'. Do not add a long explanation "
        'unless the question asks for one.'
    )
    safety = (
        'Do not claim to directly inspect the pathology images. Do not invent patient history '
        'or unsupported visual findings. This is educational content, not clinical advice.'
    )
    if prompt_style == 'strict':
        policy = (
            'Answer using only facts explicitly supported by the retrieved image descriptions. '
            'The retrieved descriptions may come from images other than the target image. '
            'If they do not answer the question, say that the retrieved descriptions are insufficient.'
        )
    else:
        policy = (
            'Treat retrieved descriptions as potentially noisy supplementary evidence. You may use '
            'general pathology knowledge to answer conceptual or definitional questions. However, '
            'when the question asks what is visible in a particular image, only state visual findings '
            'explicitly supported by the retrieved descriptions. The top results may be similar images, '
            'not the exact target image, do not assume they depict the target. If evidence is insufficient, '
            'say so rather than guessing.'
        )

    prompt = f"""You are a pathology education assistant answering a PathVQA question.
{policy}
{answer_format}
{safety}

Retrieved evidence:
{context}

Question: {query_text}
Answer:
"""
    response = client.chat(
        model=llm_model,
        messages=[{'role': 'user', 'content': prompt}],
        options={'temperature': 0.0},
    )
    return _message_content(response)

def generate_no_retrieval_response(query_text, llm_model, prompt_style='strict'):
    if prompt_style not in {'strict', 'assisted'}:
        raise ValueError("prompt_style must be 'strict' or 'assisted'")

    if prompt_style == 'assisted':
        policy = (
            'You may use general pathology knowledge to answer conceptual or definitional questions. '
            'You cannot see the associated pathology image and have no retrieved image descriptions. '
            'When the question asks what is visible in a particular image, only answer if the finding '
            'is explicitly stated in the question or follows from general knowledge without claiming '
            'to have inspected the image. Otherwise say that the image is needed. Do not invent findings.'
        )
    else:
        policy = (
            'Answer from general learned pathology knowledge where possible. You cannot see the associated '
            'pathology image. If the question requires a specific visual observation that is not stated '
            'in the question, say that the image is needed rather than inventing a finding.'
        )

    prompt = f"""You are a pathology education assistant answering a PathVQA question.
{policy}
Give the shortest answer that addresses the question, preferably a short phrase. For yes/no
questions, begin with exactly 'Yes' or 'No'. Do not add a long explanation unless requested.
Do not invent patient history. This is educational content, not clinical advice.

Question: {query_text}
Answer:
"""
    response = client.chat(
        model=llm_model,
        messages=[{'role': 'user', 'content': prompt}],
        options={'temperature': 0.0},
    )
    return _message_content(response)

def generate_target_description_response(query_text, target_description, llm_model):
    description = str(target_description or '').strip()
    if not description:
        description = 'No target-image description is available.'

    prompt = f"""You are a pathology education assistant answering a PathVQA question.
You are given a machine-generated description of the exact image associated with the
question. This description is imperfect: it may omit important visual details or contain
uncertain interpretations. Treat it as evidence, not as ground truth. You may use general
pathology knowledge for conceptual or definitional questions. For questions about what is
visible in the target image, answer only when the description supports the finding. Do not
treat an omitted finding as proof that it is absent. If the description is insufficient,
say so rather than guessing.

Give the shortest answer that addresses the question, preferably a short phrase. For
yes/no questions, begin with exactly 'Yes' or 'No'. Do not add a long explanation unless
requested. Do not claim to inspect the raw image. Do not invent patient history. This is
educational content, not clinical advice.

Generated description of the target image:
{description}

Question: {query_text}
Answer:
"""
    response = client.chat(
        model=llm_model,
        messages=[{'role': 'user', 'content': prompt}],
        options={'temperature': 0.0},
    )
    return _message_content(response)
