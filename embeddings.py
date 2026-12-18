import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


CHUNKS_FILE = Path("chunks_tokens.json")
EMBEDDINGS_FILE = Path("embeddings.npy")
METADATA_FILE = Path("embedding_metadata.json")

chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
texts = [chunk["text"] for chunk in chunks]

print(f"Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
model.max_seq_length = 256

print(f"Encoding {len(texts):,} chunks...")
embeddings = model.encode(
    texts,
    batch_size=64,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True,
)

np.save(EMBEDDINGS_FILE, embeddings)

metadata = [
    {
        "id": chunk["id"],
        "start_token": chunk["start_token"],
        "end_token": chunk["end_token"],
        "token_count": chunk["token_count"],
    }
    for chunk in chunks
]

METADATA_FILE.write_text(
    json.dumps(metadata, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print(f"Saved embeddings to {EMBEDDINGS_FILE}")
print(f"Saved metadata to {METADATA_FILE}")
print(f"Embedding shape: {embeddings.shape}")
print(f"Embedding dimensions: {embeddings.shape[1]}")