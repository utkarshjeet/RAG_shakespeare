# Shakespeare RAG

A beginner-friendly, plain-Python retrieval-augmented generation (RAG) project for asking questions about a Shakespeare text corpus.

The project chunks the source text, creates embeddings, stores vectors in ChromaDB, retrieves relevant chunks, sends those chunks to a local Ollama model, and displays answers in a simple Streamlit interface.

## How it works

1. `token_chunks.py` splits `t8.shakespeare.txt` into 220-token chunks with 40-token overlap.
2. `embeddings.py` creates 384-dimensional embeddings with `all-MiniLM-L6-v2`.
3. `chroma_store.py` stores chunk text, embeddings, and metadata in persistent ChromaDB.
4. `rag_answer.py` retrieves relevant chunks and asks Ollama to answer from them.
5. `app.py` provides a small Streamlit chat interface.

## Project structure

- `main.py` - initial document loading experiment.
- `token_chunks.py` - token-aware chunk creation.
- `chunks_tokens.json` - generated chunks.
- `embeddings.py` - embedding generation.
- `embeddings.npy` - generated embeddings.
- `embedding_metadata.json` - chunk metadata.
- `chroma_store.py` - ChromaDB loader.
- `chroma_query.py` - retrieval-only test.
- `rag_answer.py` - command-line RAG answer script.
- `app.py` - Streamlit UI.
- `RAG_PROGRESS.md` - learning progress and milestone state.
- `AGENTS.md` - project and tutoring guidance.

## Windows setup

From PowerShell in the project folder:

```powershell
cd "D:\code\AI PROJECTS\shakspear"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If activation is blocked:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Ollama

Install Ollama separately, then confirm the model is available:

```powershell
ollama list
ollama run qwen3.5:4b "Reply with OK"
```

The 4B model has previously experienced CUDA/shared-object/llama-server instability on this system. If it fails, verify Ollama/GPU stability and consider using an installed, working model by changing `MODEL_NAME` in `app.py` and the model name in `rag_answer.py`.

Ollama must remain running for [app.py](app.py) and [rag_answer.py](rag_answer.py).

## Run the UI

With Ollama running:

```powershell
cd "D:\code\AI PROJECTS\shakspear"
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```

Open the local URL shown by Streamlit, normally `http://localhost:8501`.

## Run the command-line RAG script

```powershell
cd "D:\code\AI PROJECTS\shakspear"
.\.venv\Scripts\Activate.ps1
python rag_answer.py
```

## Generated/local files

Do not commit or push:

- `.venv/`
- `chroma_db/`
- Ollama model state
- Hugging Face caches
- `.env` files or secrets

The repository includes generated chunk and embedding files so a fresh clone can inspect or rebuild the project, subject to available package/model downloads.

## Data note

The source text may include boilerplate or header text. Retrieval quality should be judged with that in mind.
