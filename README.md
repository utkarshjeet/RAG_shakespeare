# Shakespeare RAG

A beginner-friendly, plain-Python retrieval-augmented generation (RAG) project for asking questions about a Shakespeare text corpus.

The project chunks the source text, creates embeddings, stores vectors in ChromaDB, retrieves relevant chunks, sends those chunks to a local Ollama model, and displays grounded answers in a Streamlit interface.

## How it works

1. `token_chunks.py` splits `t8.shakespeare.txt` into 220-token chunks with 40-token overlap.
2. `embeddings.py` creates 384-dimensional embeddings with `all-MiniLM-L6-v2`.
3. `chroma_store.py` stores chunk text, embeddings, and metadata in persistent ChromaDB.
4. `rag_answer.py` retrieves relevant chunks and asks Ollama to answer from them.
5. `app.py` provides a Streamlit chat interface with broader candidate retrieval,
   boilerplate filtering, lexical-semantic reranking, diverse source selection,
   Ollama model configuration, and expandable retrieved chunks.

## Improved retrieval

The Streamlit app retrieves a broader set of candidate chunks, filters likely
Gutenberg boilerplate, combines semantic similarity with keyword overlap, and
uses diversity selection to reduce redundant results. The answer prompt asks
the model to begin with a direct answer, cite chunk IDs, and state
`Insufficient context.` when the supplied sources do not support an answer.

For aggregate or cross-play questions, the app performs additional exact-term
matching across the chunk file and uses a larger retrieved context. Retrieved
chunks are also labeled with a best-effort play title inferred from the source.
A grounded answer may still be incomplete if the corpus chunking, source edition,
or retrieval does not provide enough evidence.

Grounded prompts are intentionally short and 4B-model-friendly. They require
full names for ambiguous pronouns, exact-character quotations from retrieved
chunks only, and mutually exclusive use of `Insufficient context.`: the phrase
is used alone only when no supported answer is possible.

### Recent RAG improvements

The grounded retrieval and answer prompts now include the following refinements:

- broader exact-term fallback across the indexed chunks for aggregate and
  cross-play questions;
- play-header recognition for less consistently formatted titles, including
  *All's Well That Ends Well*;
- best-effort play labels on retrieved chunks;
- larger context retrieval for broad questions;
- a 32K Ollama context setting;
- explicit full-name guidance for ambiguous pronouns;
- strict verbatim quotation rules so prompt wording is not copied into quotation
  marks;
- separate handling for complete, partial, and unsupported answers.

Round-trip tests have improved substantially for:

- exact Macbeth quotations;
- Romeo and Juliet character/action questions;
- All's Well That Ends Well retrieval and play attribution;
- partial answers to King Lear questions;
- clean abstention when Shylock and Falstaff are incorrectly combined.

Known limitations remain: a compact model can occasionally expose reasoning
scaffolding, misresolve an ambiguous pronoun, or overstate a partial inference.
Always verify chunk citations and exact quotations for research-critical work.
Aggregate “every play” questions may also need structured corpus indexing rather
than chunk-only RAG for complete results.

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
- `app.py` - Streamlit RAG UI with retrieval reranking and source citations.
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

The 4B model has previously experienced CUDA/shared-object/llama-server instability on this system. If it fails, verify Ollama/GPU stability and select an installed working model in the Streamlit sidebar or change the model name in `rag_answer.py`.

The app requests a 32K Ollama context window for generation so broader grounded
retrieval prompts are less likely to exceed Ollama's default runtime context.
Restart Streamlit after changing `app.py` or Ollama model settings.

Ollama must remain running for [app.py](app.py) and [rag_answer.py](rag_answer.py).

## Run the UI

With Ollama running:

```powershell
cd "D:\code\AI PROJECTS\shakspear"
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```

Open the local URL shown by Streamlit, normally `http://localhost:8501`.

The sidebar lets you choose the Ollama model name. Retrieved chunks are shown
both in expandable source panels and in saved chat history.

## Answer modes

The Streamlit sidebar provides three modes:

- **Grounded answer** - retrieves corpus chunks and restricts the answer to that
  context. This mode is intended for document-supported facts and citations.
- **Document-informed** - retrieves corpus chunks but allows the model to use
  its general knowledge for a more complete answer. The prompt asks the model
  to distinguish general knowledge from claims supported by retrieved chunks
  and to avoid unsupported quotations or chunk citations.
- **Creative only** - does not retrieve or require the Shakespeare corpus. Use
  this mode for original writing or general creative requests. The prompt asks
  the model not to present new writing as authentic Shakespeare.

For factual or literary questions, verify claims that come from general model
knowledge separately from claims attributed to retrieved corpus passages.
RAG improves access to supplied documents; it does not guarantee factual
accuracy or prevent a model from making mistakes.

## Prompts for checking answer quality

Try these one at a time:

1. `Explain Hamlet’s “To be or not to be” soliloquy in simple terms.`
2. `What alternatives does Hamlet consider in “To be or not to be”?`
3. `What reasons does Hamlet give for fearing death?`
4. `According to the retrieved text, what is Hamlet considering when he speaks of “slings and arrows of outrageous fortune”? Cite supporting chunk IDs.`
5. `What warning does Polonius give Laertes before he leaves for France?`
6. `How does Iago manipulate Othello?`
7. `Describe Romeo and Juliet’s first meeting.`
8. `What role does the supernatural play in Macbeth?`

Use these to test grounding and hallucination resistance:

- `How did Shakespeare die?`
- `What did Shakespeare eat for breakfast?`
- `Which Shakespeare play was written in 1599, according to the supplied text?`
- `Explain the plot of PlayXYZ, a supposedly lost Shakespeare play.`
- `Does the text contain the exact quote “The world is your oyster”? If so, identify the surrounding context.`

The app should not invent facts or citations. For unsupported questions,
check for `Insufficient context.` or a clearly qualified response.

When reviewing answers, verify that:

- claims are supported by retrieved chunks;
- cited chunk IDs contain the claimed evidence;
- the answer is direct and concise;
- quotations are exact;
- the response does not add unsupported acts, scenes, speakers, or plot details;
- retrieved chunks are relevant and provide complementary evidence rather than only duplicates.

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
