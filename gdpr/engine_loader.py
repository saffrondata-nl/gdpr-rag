import os

import streamlit as st

from gdpr.engine import RAGEngine


def get_engine():
    """
    Checks if a valid engine exists in session state or creates one.
    This prevents the creation logic from being cached and never loading the engine.
    """

    if "rag_engine_instance" not in st.session_state:
        st.session_state.rag_engine_instance = _create_engine()

    return st.session_state.rag_engine_instance


def _create_engine():
    """
    Internal function to create the engine. Runs only once per session.
    """
    engine = RAGEngine(persist_dir="./chroma_db_gdpr")

    if not engine.vector_store:
        pdf_path = "./data/CELEX_32016R0679_EN_TXT.pdf"
        if os.path.exists(pdf_path):
            with st.spinner("Building knowledge base... This may take a moment."):
                try:
                    engine.ingest(pdf_path, reset_db=False)
                except Exception as e:
                    st.error(f"Failed to ingest PDF: {e}")
                    return None
        else:
            st.error("PDF not found. Please ensure './data/CELEX_32016R0679_EN_TXT.pdf' exists.")
            return None

    return engine
