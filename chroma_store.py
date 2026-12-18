import json
from pathlib import Path

import chromadb
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
CHUNKS_FILE = PROJECT_DIR / "chunks_tokens.json"
EMBEDDINGS_FILE = PROJECT_DIR / "embeddings.npy"
CHROMA_DIR = PROJECT_DIR / "chroma_db"

chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
embeddings = np.load(EMBEDDINGS_FILE)

print(f"Chunks: {len(chunks):,}")
print(f"Embeddings: {embeddings.shape}")

if len(chunks) != embeddings.shape[0]:
    raise ValueError("Chunk count and embedding count do not match.")

client = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection = client.get_or_create_collection(
    name="shakespeare_chunks",
    metadata={"hnsw:space": "cosine"},
)

# Upsert lets this script be rerun safely.
batch_size = 500
for start in range(0, len(chunks), batch_size):
    end = min(start + batch_size, len(chunks))
    batch = chunks[start:end]

    collection.upsert(
        ids=[str(chunk["id"]) for chunk in batch],
        embeddings=embeddings[start:end].tolist(),
        documents=[chunk["text"] for chunk in batch],
        metadatas=[
            {
                "start_token": chunk["start_token"],
                "end_token": chunk["end_token"],
                "token_count": chunk["token_count"],
            }
            for chunk in batch
        ],
    )
    print(f"Stored chunks {start + 1:,}-{end:,}")

print(f"Collection count: {collection.count():,}")
print(f"Database directory: {CHROMA_DIR}")