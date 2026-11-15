import streamlit as st

from pages.enduser.rag_query import rag_page

st.set_page_config(page_title='PathVQA RAG', page_icon='🔬', layout='wide')

rag_page()
