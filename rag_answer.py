import json
import urllib.request
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


PROJECT_DIR = Path(__file__).resolve().parent
CHROMA_DIR = PROJECT_DIR / "chroma_db"

query = "To be or not to be, the slings and arrows of outrageous fortune"

model = SentenceTransformer("all-MiniLM-L6-v2")
model.max_seq_length = 256
query_embedding = model.encode(
    [query],
    convert_to_numpy=True,
    normalize_embeddings=True,
)[0].tolist()

client = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection = client.get_or_create_collection(
    name="shakespeare_chunks",
    metadata={"hnsw:space": "cosine"},
)

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5,
    include=["documents", "metadatas", "distances"],
)

context_parts = []
for chunk_id, distance, document in zip(
    results["ids"][0],
    results["distances"][0],
    results["documents"][0],
):
    context_parts.append(
        f"[Chunk {chunk_id}, cosine distance {distance:.4f}]\n{document}"
    )

context = "\n\n".join(context_parts)

prompt = f"""Answer using only the supplied context.

Question: {query}

Instructions:
- Answer concisely, using enough sentences to answer the question clearly.
- Explain Hamlet's alternatives: suffering life's troubles or acting to end them.
- Mention death/sleep and uncertainty about dreams after death only if supported.
- Cite relevant chunk IDs, for example "(Chunk 1673)".
- Do not mention other plays or authors.
- If the context does not support an answer, say "Insufficient context."

Context:
{context}
"""

request = urllib.request.Request(
    "http://127.0.0.1:11434/api/generate",
    data=json.dumps(
        {
            "model": "qwen3.5:4b",
            "prompt": prompt,
            "stream": False,
            "think": False,
        }
    ).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)

with urllib.request.urlopen(request, timeout=180) as response:
    answer = json.loads(response.read().decode("utf-8"))

print(answer["response"])