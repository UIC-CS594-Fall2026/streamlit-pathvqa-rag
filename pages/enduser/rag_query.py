from pathlib import Path

import streamlit as st
from PIL import Image

from config import CHAT_MODEL, EMBED_MODEL, INDEX_DIR, PLIP_MODEL
from utils.evaluation_utils import get_available_plip_devices
from utils.intent_utils import extract_image_search_query
from utils.ollama_utils import (
    generate_rag_response,
    get_conversational_response,
    get_ollama_models,
)
from utils.query_utils import load_indices, query_multiple_indices


def _init_state():
    defaults = {'chat_history': [], 'current_query': None, 'busy': False}
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

@st.cache_resource(show_spinner=False)
def _load_indices(index_dir):
    return load_indices(index_dir)

@st.cache_data(ttl=300, show_spinner=False)
def _available_plip_devices():
    return get_available_plip_devices()

def _resolve_image_path(image_path):
    path = Path(image_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[2] / path
    return path

def _record_score_caption(record):
    score_bits = [f"combined={record.get('score', 0.0):.4f}"]
    if record.get('description_score') is not None:
        score_bits.append(f"description={record['description_score']:.4f}")
    if record.get('plip_score') is not None:
        score_bits.append(f"PLIP={record['plip_score']:.4f}")
    split = record.get('split')
    if split:
        score_bits.append(f"split={split}")
    return ' · '.join(score_bits)

def _render_image_gallery(entry):
    results = entry.get('retrieved_records', [])
    if not results:
        st.info('No matching PathVQA images were found.')
        return

    columns = st.columns(2)
    for i, record in enumerate(results):
        with columns[i % 2], st.container(border=True):
            st.markdown(f"**Rank {i + 1}** · `{record.get('image_id', 'unknown')}`")
            image_path = record.get('image_path')
            resolved_path = _resolve_image_path(image_path) if image_path else None
            if resolved_path and resolved_path.is_file():
                st.image(str(resolved_path), use_container_width=True)
            else:
                st.warning('Image file is not available locally.')
            st.write(record.get('description', 'No description available.'))
            st.caption(_record_score_caption(record))

def _render_evidence(entry):
    results = entry.get('retrieved_records', [])
    if not results:
        return

    with st.expander(f"📚 Retrieved Images & Descriptions ({len(results)})"):
        for i, record in enumerate(results, start=1):
            st.markdown(f"**Rank {i}** · Image ID: `{record.get('image_id', 'unknown')}`")
            image_path = record.get('image_path')
            resolved_path = _resolve_image_path(image_path) if image_path else None
            if resolved_path and resolved_path.is_file():
                try:
                    with Image.open(resolved_path) as image:
                        st.image(image.convert('RGB'), width=420)
                except Exception:
                    st.caption('Image preview unavailable.')
            st.write(record.get('description', 'No description available.'))
            st.caption(_record_score_caption(record))
            if i != len(results):
                st.markdown('---')

def rag_page():
    _init_state()

    st.sidebar.markdown('---')
    installed_models = get_ollama_models()
    if installed_models:
        model_options = installed_models
        default_model_index = (
            model_options.index(CHAT_MODEL) if CHAT_MODEL in model_options else 0
        )
    else:
        model_options = [CHAT_MODEL]
        default_model_index = 0
    llm_model = st.sidebar.selectbox(
        'LLM Model', model_options, index=default_model_index
    )
    k = st.sidebar.slider('Number of top results (k)', 1, 10, 5)

    try:
        indices = _load_indices(INDEX_DIR)
    except Exception as e:
        st.title(':material/chat: RAG Querying')
        st.error(f"Could not load the PathVQA index: {e}")
        st.info('Run the download, description-generation, and index-building commands in README.md first.')
        return

    has_plip = indices['plip'] is not None
    modes = ['description']
    if has_plip:
        modes = ['hybrid', 'description', 'plip']
    mode = st.sidebar.selectbox('Retrieval mode', modes)
    plip_device = 'auto'
    if has_plip and mode in {'hybrid', 'plip'}:
        device_options = _available_plip_devices()
        plip_device = st.sidebar.selectbox(
            'PLIP query device', device_options, index=0,
            help='Only devices detected by the installed PyTorch build are listed.',
        )
    alpha = 0.5
    if mode == 'hybrid':
        alpha = st.sidebar.slider(
            'Description weight', 0.0, 1.0, 0.5, 0.05,
            help='1.0 uses descriptions only, 0.0 uses PLIP only.',
        )

    st.sidebar.markdown('---')
    st.sidebar.markdown(f'Embedding model: `{EMBED_MODEL}`')
    st.sidebar.markdown(f"PLIP model: `{PLIP_MODEL if has_plip else 'not indexed'}`")
    if not installed_models:
        st.sidebar.warning('Ollama is not reachable. Start Ollama and pull a chat model.')

    st.title(':material/chat: RAG Querying')

    for entry in st.session_state.chat_history:
        with st.chat_message('user'):
            st.markdown(entry['user_query'])
        if entry.get('assistant_response') is not None:
            with st.chat_message('assistant'):
                st.markdown(entry['assistant_response'])
                if entry.get('display_mode') == 'image_search':
                    _render_image_gallery(entry)
                else:
                    _render_evidence(entry)

    user_query = st.chat_input('Ask a question about pathology images...')
    if user_query and not st.session_state.busy:
        st.session_state.busy = True
        st.session_state.current_query = user_query
        st.session_state.chat_history.append({
            'user_query': user_query,
            'assistant_response': None,
            'retrieved_records': [],
            'display_mode': 'answer',
        })
        st.rerun()

    if st.session_state.busy and st.session_state.current_query:
        query = st.session_state.current_query
        current = st.session_state.chat_history[-1]
        try:
            conversational_answer = get_conversational_response(query)
            image_search_query = extract_image_search_query(query)
            if conversational_answer is not None:
                answer = conversational_answer
                results = []
                display_mode = 'answer'
            elif image_search_query is not None:
                with st.spinner('Searching the PathVQA image collection...'):
                    results = query_multiple_indices(
                        indices, image_search_query, EMBED_MODEL, k=k, mode=mode,
                        alpha=alpha, plip_model=PLIP_MODEL, plip_device=plip_device,
                        plip_threads=1,
                    )
                answer = f"Here are the closest matching PathVQA images for '{image_search_query}'."
                display_mode = 'image_search'
            else:
                with st.spinner('Searching pathology images and generating an answer...'):
                    results = query_multiple_indices(
                        indices, query, EMBED_MODEL, k=k, mode=mode,
                        alpha=alpha, plip_model=PLIP_MODEL, plip_device=plip_device,
                        plip_threads=1,
                    )
                    answer = generate_rag_response(
                        query, results, llm_model, prompt_style='assisted'
                    )
                display_mode = 'answer'
            current['assistant_response'] = answer
            current['retrieved_records'] = results
            current['display_mode'] = display_mode
        except Exception as e:
            current['assistant_response'] = f"Error: {e}"
            current['retrieved_records'] = []
        finally:
            st.session_state.busy = False
            st.session_state.current_query = None
        st.rerun()
