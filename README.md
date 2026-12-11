# Dr. R. Sathyanarayana Corpus — Gemini RAG

A complete, ready-to-deploy Retrieval-Augmented Generation (RAG) system over the collected works of Padma Shri Mahamahopādhyāya Dr. R. Sathyanarayana (183 works, ~1.95M words across English, Kannada, and Sanskrit/Hindi), using **Google Gemini** (`gemini-embedding-001` + `gemini-3.5-flash-lite`) as the answering agent.

## What's Included

- **`chunks.json.gz`** — Pre-chunked corpus (11,525 chunks of ~200 words with 30-word overlap), already extracted from `All works of RaSa.rar` and enriched with `title`, `category`, `language`, and `voice` metadata from `Catalogue of works.csv`.
- **`build_index_colab.ipynb`** — Google Colab notebook to embed `chunks.json.gz` (or re-unpack `All works of RaSa.rar`) into `index.npz` using `gemini-embedding-001`, with resumable caching and an interactive Gemini RAG test cell.
- **`rag_engine.py`** — Core Python RAG engine featuring Hybrid Retrieval (dense cosine similarity + pure-Python BM25 with IAST diacritic folding fused via Reciprocal Rank Fusion), metadata filters, follow-up query rewriting, and streaming Gemini answers with inline `[1]` citations.
- **`app.py`** — Streamlit chat interface ready for local use or deployment on [Streamlit Community Cloud](https://share.streamlit.io).
- **`requirements.txt`** — Minimal Python dependencies.

## Quick Start

### 1. Build the semantic embedding index (`index.npz`) in Google Colab
1. Open `build_index_colab.ipynb` in [Google Colab](https://colab.research.google.com).
2. In Colab Secrets (key icon on the left), add `GEMINI_KEY` with your Gemini API key and enable notebook access.
3. Upload `chunks.json.gz` (fast — no RAR unpacking needed!) or `All works of RaSa.rar` to `/content/` (or Google Drive).
4. Run all cells. Cell 3 is resumable if you hit free-tier quota. Download the generated `index.npz`.

> **Tip:** You can test `app.py` or `rag_engine.py` *immediately* before building `index.npz` — it automatically falls back to keyword (BM25) retrieval + Gemini answering until `index.npz` is placed in the same folder.

### 2. Run Locally
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-api-key"
streamlit run app.py
```

Or query from the command line:
```bash
GEMINI_API_KEY="your-api-key" python rag_engine.py "How does Dr. Sathyanarayana explain the 22 shrutis?"
```

### 3. Deploy to Streamlit Community Cloud
1. Push `app.py`, `rag_engine.py`, `requirements.txt`, `chunks.json.gz`, and `index.npz` to a (private or public) GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), connect your repository, and set `app.py` as the main file.
3. Under **App Settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your-api-key"
   ```
