import streamlit as st

from gdpr.engine_loader import get_engine

# --- Page Config ---
st.set_page_config(
    page_title="GDPR RAG Assistant",
    page_icon=":material/globe_book:",
    layout="wide",
)

# --- 1. HEADER CONTAINER ---
with st.container():
    st.title(":material/robot_2: GDPR RAG Assistant")
    st.markdown("Ask questions about the General Data Protection Regulation (GDPR)!")
    st.warning(
        ":bangbang: **DISCLAIMER:** This tool is for **informational and entertainment purposes only**. It is not legal advice. Always verify with the [official source](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32016R0679). :bangbang:"
    )

    expand = st.expander("Sources", icon=":material/info:")
    # ruff: disable[W291]
    with expand:
        st.markdown("""
        **Source PDF:** [Official GDPR Text](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32016R0679)
        **Model:** Llama 3.1 8B (Groq)
        **Vector DB:** ChromaDB (Local)
        **Embeddings:** Sentence-Transformers
        **Framework:** LangChain
        """)
        st.link_button(
            "Github", "https://github.com/saffrondata-nl/gdpr-rag", icon=":material/code:"
        )
    # ruff: enable[W291]


# --- 2. CHAT INTERFACE ---
st.divider()
with st.container():
    prompt = st.chat_input("Ask a question about the GDPR...")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        engine = get_engine()

        if engine:
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        response = engine.query(prompt)
                        st.markdown(response)
                        st.session_state.messages.append({"role": "assistant", "content": response})
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
        else:
            st.error("Engine not initialized.")

# --- 3. FOOTER ---
st.divider()
# ruff: disable[W293]
with st.container():
    expand2 = st.expander("Terms of Use", icon=":material/task_alt:")
    with expand2:
        st.markdown("""
        **Disclaimer:** This tool is for **informational purposes only**. Not legal advice.

        AI may hallucinate. Consult official sources or a lawyer.

        **Liability:** Developer not liable for damages. Software is provided "as is", without warranty of any kind.
        """)

    expand3 = st.expander("Privacy Policy", icon=":material/developer_guide:")
    with expand3:
        st.markdown("""
        **Data Controller:** Saffron Data BV

        **Data Collection:** No chat history stored. Queries processed in real-time.

        **Third Parties:** Queries sent to Groq API.

        **Cookies:** None used.

        **Rights:** You have the right to access/erase data. Since none is stored, no action needed.
        """)
# ruff: enable[W293]

st.divider()
with st.container():
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**© 2026 Saffron Data BV**")
        c1, c2, c3, c4, c5, c6 = st.columns(6, gap="xxsmall")
        with c1:
            st.link_button("", "mailto:info@saffrondata.nl", icon=":material/email:")
        with c2:
            st.link_button("", "https://saffrondata.nl", icon=":material/link:")
        st.markdown("Nieuwe Gracht 3, 2011NB Haarlem")
        st.markdown("KVK 98472690 | BTW nr. NL86851038B01")
