# Shakespeare RAG Learning Progress

## Goal
Teach the user to build a first plain-Python RAG project incrementally.

## Project location
D:\code\AI PROJECTS\shakspear

## Source file
t8.shakespeare.txt

## Completed
- Python virtual environment created.
- Document loaded in main.py.
- Basic word-based chunks created in chunks.json.
- Token-aware chunking implemented in token_chunks.py.
- Chunk size set to 220 tokens with 40-token overlap.
- chunks_tokens.json created with 8,194 chunks.
- Embeddings created in embeddings.py.
- embeddings.npy created with shape (8194, 384), dtype float32.
- embedding_metadata.json created with 8,194 rows.
- Chunk, metadata, and embedding counts match.
- chromadb installed and persistent ChromaDB collection created.
- ChromaDB collection verified with 8,194 chunks and associated embeddings/documents/metadata.
- Retrieval-only tests completed; relevant Hamlet soliloquy text was retrieved (including Chunk 1673).
- Ollama generation pipeline tested with qwen3.5:4b and qwen3.5:0.8b.
- A grounded Hamlet answer was verified with a relevant chunk citation.
- Ollama 4B GPU runs previously crashed with a CUDA/shared-object/llama-server error and should be considered unstable until rerun successfully.
- Streamlit verified in the project virtual environment (Streamlit 1.68.0).
- Minimal RAG [app.py](app.py) created and served successfully on http://localhost:8501.
- The app is configured for the installed Ollama model qwen3.5:4b.

## Current milestone
Use the running Streamlit app to ask RAG questions and verify that answers and retrieved chunks appear.

## Next milestone
Improve retrieval quality and reduce irrelevant top results.
Do not begin retrieval tuning while UI verification is incomplete.

## Known caveats
- The source includes Project Gutenberg front matter and may retrieve boilerplate.
- The source may contain copyright/legal and header text; remove or exclude this
  boilerplate before judging retrieval quality.
- 220-token chunks fit the all-MiniLM-L6-v2 model's 256-token limit.
- Semantic retrieval can return unrelated top chunks; the exact soliloquy was observed in Rank 2 in an earlier top-5 test.
- Ollama thinking models can place output in `thinking` instead of `response`; use `"think": false` for this pipeline until a needed behavior requires otherwise.
- An Ollama 4B CUDA/shared-object failure was observed. Use a known-working model or CPU/GPU configuration and verify before relying on 4B.
- ChromaDB data is local generated state and should remain ignored.
- Hugging Face unauthenticated-request warnings are not themselves project failures.
- This session is not yet guaranteed to be remembered across separate chats.

## Resume rules
- Read AGENTS.md and RAG_PROGRESS.md before teaching.
- Continue only from the current milestone.
- Do not repeat completed lessons unless needed for debugging.
- Give one milestone at a time.
- Prefer exact Windows PowerShell commands and beginner explanations.
- Ask for command output/errors at checkpoints.
- Update this file only after the user confirms a milestone.
- Keep responses concise enough for a beginner.
- Do not use LangChain as a substitute for understanding the plain-Python pipeline.

## Teaching preferences
- Beginner-friendly.
- Exact file names and terminal commands.
- Explain why a step exists.
- Small increments.
- Ask for output/errors when verification is needed.
