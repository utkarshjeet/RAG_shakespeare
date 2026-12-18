import json
import urllib.error
import urllib.request
from pathlib import Path

import chromadb
import streamlit as st
from sentence_transformers import SentenceTransformer


PROJECT_DIR = Path(__file__).resolve().parent
CHROMA_DIR = PROJECT_DIR / "chroma_db"
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL_NAME = "qwen3.5:4b"


@st.cache_resource
def load_embedding_model():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    model.max_seq_length = 256
    return model


@st.cache_resource
def load_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name="shakespeare_chunks",
        metadata={"hnsw:space": "cosine"},
    )


def ask_ollama(prompt):
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(
            {
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False,
                "think": False,
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))

    return result.get("response", "").strip()


st.set_page_config(page_title="Shakespeare RAG", page_icon="📖")
st.title("Shakespeare RAG")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask about Shakespeare...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    try:
        embedding_model = load_embedding_model()
        collection = load_collection()

        query_embedding = embedding_model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0].tolist()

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

Question: {question}

Instructions:
- Give exactly 3 short sentences.
- Cite relevant chunk IDs, for example "(Chunk 1673)".
- Do not mention other plays or authors.
- If the context does not support an answer, say "Insufficient context."

Context:
{context}
"""

        with st.chat_message("assistant"):
            with st.spinner("Searching Shakespeare text and generating answer..."):
                answer = ask_ollama(prompt)
                st.markdown(answer)
                with st.expander("Retrieved chunks"):
                    st.markdown(context)

        st.session_state.messages.append({"role": "assistant", "content": answer})

    except urllib.error.URLError:
        st.error(
            "Cannot reach Ollama at 127.0.0.1:11434. "
            "Make sure the Ollama app or Ollama service is running."
        )
    except Exception as error:
        st.error(f"The RAG request failed: {error}")
