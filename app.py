"""
Streamlit Web App for the Dr. R. Sathyanarayana RAG Chatbot (Gemini Answering Agent).
Deployable directly to Streamlit Community Cloud (share.streamlit.io) or locally via:
    streamlit run app.py
"""

import os
import streamlit as st

from rag_engine import DEFAULT_CHAT_MODEL, RaSaRAG

st.set_page_config(
    page_title="Dr. R. Sathyanarayana Corpus — Gemini RAG",
    page_icon="🎼",
    layout="wide",
)

st.title("Dr. R. Sathyanarayana — Scholarly RAG Assistant")
st.caption(
    "Ask questions in English or Kannada across 183 works (musicology, danceology, critical editions, Srividya, and Samskaras), answered by Gemini with source citations."
)


def get_api_key() -> str:
    if "GEMINI_API_KEY" in st.secrets:
        return st.secrets["GEMINI_API_KEY"]
    if "GEMINI_KEY" in st.secrets:
        return st.secrets["GEMINI_KEY"]
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GEMINI_KEY") or ""


@st.cache_resource(show_spinner="Loading Dr. R. Sathyanarayana corpus index...")
def load_rag(api_key: str) -> RaSaRAG:
    return RaSaRAG(api_key=api_key)


api_key = get_api_key()

with st.sidebar:
    st.header("Settings")
    if not api_key:
        api_key = st.text_input("Gemini API Key", type="password", help="Or set GEMINI_API_KEY in Streamlit Secrets.")

    chat_model = st.selectbox(
        "Gemini Answering Model",
        options=["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.5-pro"],
        index=0,
    )
    top_k = st.slider("Retrieved passages (Top-K)", min_value=3, max_value=15, value=8)
    temperature = st.slider("Temperature", min_value=0.0, max_value=0.7, value=0.2, step=0.05)

if not api_key:
    st.info("Enter your Gemini API key in the sidebar (or configure `GEMINI_API_KEY` in Streamlit Secrets) to begin.")
    st.stop()

try:
    rag = load_rag(api_key)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

filters = rag.available_filters()

with st.sidebar:
    if rag.has_dense_index:
        retrieval_mode = st.radio(
            "Retrieval Mode",
            options=["hybrid", "dense", "bm25"],
            format_func=lambda m: {
                "hybrid": "Hybrid (Semantic + Keyword)",
                "dense": "Semantic only (Embeddings)",
                "bm25": "Keyword only (BM25)",
            }[m],
            index=0,
        )
        st.success(f"Dense index active ({len(rag.chunks):,} chunks)")
    else:
        retrieval_mode = "bm25"
        st.warning(
            "Running in keyword (BM25) mode because `index.npz` is not present yet. "
            "Run `build_index_colab.ipynb` to enable full semantic + hybrid search."
        )

    st.divider()
    st.subheader("Corpus Filters")
    selected_langs = st.multiselect("Language", options=filters["languages"], default=[])
    selected_cats = st.multiselect("Category", options=filters["categories"], default=[])
    selected_voices = st.multiselect("Voice", options=filters["voices"], default=[])

    st.divider()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Example starter prompts when chat is empty
if not st.session_state.messages:
    st.markdown("**Try asking:**")
    examples = [
        "How does Dr. Sathyanarayana explain the concept of 22 shrutis?",
        "What does he write about the origins of the Veena keyboard in Caturdandiprakashika?",
        "ಶ್ರೀವಿದ್ಯೆಯಲ್ಲಿ ಬಹಿರ್ಯಾಗ, ಅಂತರ್ಯಾಗ ಮತ್ತು ಮಹಾಯಾಗಗಳ ವ್ಯತ್ಯಾಸವೇನು?",
        "What is the role of the Guru in Srividya according to his works?",
    ]
    cols = st.columns(2)
    for i, ex in enumerate(examples):
        if cols[i % 2].button(ex, use_container_width=True):
            st.session_state.pending_prompt = ex
            st.rerun()

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"Sources consulted ({len(msg['sources'])})"):
                for idx, s in enumerate(msg["sources"], start=1):
                    st.markdown(
                        f"**[{idx}] {s['title']}**  \n"
                        f"*{s['category']} · {s['language']} · {s['voice']}*"
                    )
                    st.caption(s["text"])
                    st.divider()

prompt = st.chat_input("Ask a question in English or Kannada...")
if "pending_prompt" in st.session_state:
    prompt = st.session_state.pop("pending_prompt")

if prompt:
    history_for_rag = [
        {"role": m["role"], "content": m["content"]} for m in st.session_state.messages
    ]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching corpus and consulting Gemini..."):
            stream, passages = rag.answer_stream(
                question=prompt,
                history=history_for_rag,
                top_k=top_k,
                mode=retrieval_mode,
                categories=selected_cats or None,
                languages=selected_langs or None,
                voices=selected_voices or None,
                model=chat_model,
                temperature=temperature,
            )
            full_response = st.write_stream(stream)

        serialized_sources = [
            {
                "title": p.title,
                "category": p.category,
                "language": p.language,
                "voice": p.voice,
                "text": p.text,
            }
            for p in passages
        ]
        if serialized_sources:
            with st.expander(f"Sources consulted ({len(serialized_sources)})"):
                for idx, s in enumerate(serialized_sources, start=1):
                    st.markdown(
                        f"**[{idx}] {s['title']}**  \n"
                        f"*{s['category']} · {s['language']} · {s['voice']}*"
                    )
                    st.caption(s["text"])
                    st.divider()

    st.session_state.messages.append(
        {"role": "assistant", "content": full_response, "sources": serialized_sources}
    )
