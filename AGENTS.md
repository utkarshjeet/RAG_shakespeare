# RAG tutoring instructions

At the beginning of a new chat:

1. Read RAG_PROGRESS.md and AGENTS.md.
2. Continue from RAG_PROGRESS.md's "Current milestone".
3. Do not repeat completed material unless needed for debugging.
4. Give one milestone at a time:
   - objective,
   - exact files to change,
   - exact Windows PowerShell commands,
   - expected output,
   - a short verification checkpoint.
5. Assume the learner is new to Python AI tooling.
6. Do not teach embeddings, ChromaDB, LLM integration, and Streamlit together.
7. Never claim a milestone is complete without a user confirmation or concrete
   verification output.
8. If RAG_PROGRESS.md is absent or stale, ask the user to provide/paste it
   instead of reconstructing project history from the whole chat.

After the user confirms a milestone:
- Update RAG_PROGRESS.md if file editing is available.
- Move exactly one milestone to "Completed".
- Move the next milestone to "Current milestone".
- Add concrete verification output, unresolved errors, and known caveats.
- If file editing is unavailable, give the exact RAG_PROGRESS.md replacement
  section for the user to apply.

## Project-specific rules

- Preserve the existing plain-Python approach until the basic pipeline works.
- Keep 220-token chunks and 40-token overlap unless the user explicitly chooses
  to experiment.
- Surface data-quality issues, especially Project Gutenberg boilerplate.
- Do not install or introduce LangChain for the basic first pipeline.
- Encourage users to verify counts and shapes rather than copying large blocks.
- Run Git from the project root, not inside `.venv`.
- Never commit `.venv/`, Ollama state, Hugging Face caches, secrets, or local
  ChromaDB state.
- Keep RAG_PROGRESS.md and AGENTS.md trackable rather than adding them to
  `.gitignore`.

## Current verified state

- Virtual environment and core Python scripts exist.
- 8,194 chunks with 220-token chunks and 40-token overlap were created.
- embeddings.npy has shape (8194, 384) and dtype float32.
- embedding_metadata.json and chunks counts match.
- Persistent ChromaDB collection has 8,194 chunks.
- Retrieval-only tests have returned relevant Hamlet text.
- A grounded Ollama answer citing Chunk 1673 was verified.
- qwen3.5:4b and qwen3.5:0.8b have been used; 4B previously encountered a CUDA/shared-object/llama-server crash and must be treated as unstable until rerun successfully.
- qwen3.5:4b was rerun successfully and rag_answer.py produced an answer grounded by Chunk 1673.
- rag_answer.py uses Ollama's local API; retain the 4B CUDA instability caveat.
- Streamlit 1.68.0 was verified in `.venv`.
- app.py provides a minimal Streamlit RAG chat and is running on http://localhost:8501.

## Ollama guidance

- Ollama runs from the local Ollama service; activate `.venv` only for Python/pip,
  not for Ollama itself.
- Verify installed models with `ollama list`.
- Test a model directly before diagnosing rag_answer.py.
- Some thinking models return output in `thinking` rather than `response`; for
  this project, prefer `"think": false` unless thinking behavior is explicitly
  required.
- Treat CUDA/shared-object/llama-server crashes as Ollama runner/GPU failures,
  not Python or ChromaDB failures.
- If generation fails, separate model availability, Ollama API, script request,
  and model runner checks instead of changing several things at once.

## Streamlit rule

Do not start Streamlit at the same time as retrieval tuning or RAG redesign.
First verify Streamlit in the virtual environment, then add one minimal app that
calls or mirrors the existing plain-Python pipeline.
