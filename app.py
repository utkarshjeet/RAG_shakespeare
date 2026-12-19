import json
import re
import urllib.error
import urllib.request
from pathlib import Path

import chromadb
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer


PROJECT_DIR = Path(__file__).resolve().parent
CHROMA_DIR = PROJECT_DIR / "chroma_db"
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
DEFAULT_MODEL_NAME = "qwen3.5:4b"
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "is", "it", "of", "on", "or", "that", "the", "to", "was", "what",
    "when", "where", "which", "who", "with",
}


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


def ask_ollama(prompt, model_name):
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(
            {
                "model": model_name,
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


def tokenize(text):
    words = re.findall(r"[a-z0-9']+", text.lower())
    return [word for word in words if word not in STOP_WORDS]


def is_likely_gutenberg_boilerplate(text):
    lowered = text.lower()
    boilerplate_markers = (
        "project gutenberg",
        "gutenberg-tm",
        "project gutenberg literary archive",
        "this e-book",
        "end of the project gutenberg",
        "start of this project gutenberg",
        "www.gutenberg.org",
    )
    return any(marker in lowered for marker in boilerplate_markers)


def lexical_overlap(query, document):
    query_terms = set(tokenize(query))
    if not query_terms:
        return 0.0
    document_terms = set(tokenize(document))
    return len(query_terms & document_terms) / len(query_terms)


def retrieve_chunks(question, embedding_model, collection, final_count=5):
    candidate_count = min(30, collection.count())
    if candidate_count == 0:
        return []

    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0]

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=candidate_count,
        include=["documents", "metadatas", "distances"],
    )

    candidates = []
    seen_prefixes = set()
    for chunk_id, distance, document in zip(
        results["ids"][0],
        results["distances"][0],
        results["documents"][0],
    ):
        if not document or is_likely_gutenberg_boilerplate(document):
            continue

        prefix = re.sub(r"\s+", " ", document[:180]).strip().lower()
        if prefix in seen_prefixes:
            continue
        seen_prefixes.add(prefix)
        candidates.append((str(chunk_id), float(distance), document))

    if not candidates:
        return []

    documents = [candidate[2] for candidate in candidates]
    document_embeddings = embedding_model.encode(
        documents,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    semantic_scores = document_embeddings @ query_embedding
    lexical_scores = np.array(
        [lexical_overlap(question, document) for document in documents],
        dtype=float,
    )

    combined_scores = 0.85 * semantic_scores + 0.15 * lexical_scores
    remaining = list(range(len(candidates)))
    selected = []

    while remaining and len(selected) < final_count:
        if not selected:
            chosen = max(remaining, key=lambda index: combined_scores[index])
        else:
            def mmr_score(index):
                redundancy = max(
                    float(document_embeddings[index] @ document_embeddings[picked])
                    for picked in selected
                )
                return 0.75 * float(combined_scores[index]) - 0.25 * redundancy

            chosen = max(remaining, key=mmr_score)

        selected.append(chosen)
        remaining.remove(chosen)

    return [
        {
            "id": candidates[index][0],
            "distance": candidates[index][1],
            "document": candidates[index][2],
            "score": float(combined_scores[index]),
        }
        for index in selected
    ]


def build_prompt(question, retrieved_chunks, recent_messages):
    context = "\n\n".join(
        f"[Chunk {chunk['id']}]\n{chunk['document']}"
        for chunk in retrieved_chunks
    )

    conversation = "\n".join(
        f"{message['role'].title()}: {message['content']}"
        for message in recent_messages[-4:]
    )

    return f"""You are a careful Shakespeare reading assistant.

Answer the question using only the supplied context. You may use the recent conversation only to understand pronouns or references; it is not evidence.

Rules:
- Begin with a direct answer.
- Explain the evidence in 1-3 concise sentences.
- Cite the supporting chunk ID(s) inline, for example "(Chunk 1673)".
- Do not invent quotations, acts, scenes, speakers, or facts not supported by the context.
- If the supplied context is insufficient, say exactly: "Insufficient context."
- Do not mention other plays or authors unless explicitly asked and supported.

Question:
{question}

Recent conversation:
{conversation or "None"}

Context:
{context}
"""


st.set_page_config(page_title="Shakespeare RAG", page_icon="📖", layout="wide")
st.title("📖 Shakespeare RAG")
st.caption("Grounded answers from the project text, with retrieved sources.")

with st.sidebar:
    st.header("Settings")
    model_name = st.text_input("Ollama model", value=DEFAULT_MODEL_NAME)
    st.caption("The Ollama service must be running locally.")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("chunks"):
            with st.expander("Retrieved chunks"):
                for chunk in message["chunks"]:
                    st.markdown(
                        f"**Chunk {chunk['id']}** · "
                        f"retrieval score {chunk['score']:.3f}"
                    )
                    st.write(chunk["document"])

question = st.chat_input("Ask about Shakespeare...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    try:
        embedding_model = load_embedding_model()
        collection = load_collection()
        retrieved_chunks = retrieve_chunks(
            question,
            embedding_model,
            collection,
            final_count=5,
        )

        with st.chat_message("assistant"):
            with st.spinner("Retrieving sources and generating answer..."):
                if not retrieved_chunks:
                    answer = "Insufficient context."
                else:
                    recent_messages = [
                        message
                        for message in st.session_state.messages[:-1]
                        if message["role"] in {"user", "assistant"}
                    ]
                    prompt = build_prompt(question, retrieved_chunks, recent_messages)
                    answer = ask_ollama(prompt, model_name.strip() or DEFAULT_MODEL_NAME)

                st.markdown(answer)
                if retrieved_chunks:
                    with st.expander("Retrieved chunks"):
                        for chunk in retrieved_chunks:
                            st.markdown(
                                f"**Chunk {chunk['id']}** · "
                                f"retrieval score {chunk['score']:.3f}"
                            )
                            st.write(chunk["document"])

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "chunks": retrieved_chunks,
            }
        )

    except urllib.error.HTTPError as error:
        st.error(f"Ollama returned HTTP {error.code}: {error.reason}")
    except urllib.error.URLError:
        st.error(
            "Cannot reach Ollama at 127.0.0.1:11434. "
            "Start the Ollama app/service and verify the selected model."
        )
    except Exception as error:
        st.error(f"The RAG request failed: {error}")
