from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

PROJECT_DIR = Path(__file__).resolve().parent
CHROMA_DIR = PROJECT_DIR / "chroma_db"
COLLECTION_NAME = "shakespeare_chunks"

client = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
)

count = collection.count()
print(f"Collection count: {count:,}")
if count != 8194:
    raise RuntimeError(f"Expected 8194 chunks, found {count:,}")

query = "To be or not to be, the slings and arrows of outrageous fortune"
print(f"\nQuery: {query}")

model = SentenceTransformer("all-MiniLM-L6-v2")
model.max_seq_length = 256
query_embedding = model.encode(
    [query],
    convert_to_numpy=True,
    normalize_embeddings=True,
)[0].tolist()

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5,
    include=["documents", "metadatas", "distances"],
)

for rank, (chunk_id, distance, document, metadata) in enumerate(
    zip(
        results["ids"][0],
        results["distances"][0],
        results["documents"][0],
        results["metadatas"][0],
    ),
    start=1,
):
    print(f"\nRank {rank}")
    print(f"ID: {chunk_id}")
    print(f"Cosine distance: {distance:.6f}")
    print(f"Metadata: {metadata}")
    print(f"Text: {document[:500].replace(chr(10), ' ')}")