import json
import re
import urllib.error
import urllib.request
from array import array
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


@st.cache_data
def load_chunk_records():
    chunks_file = PROJECT_DIR / "chunks_tokens.json"
    return json.loads(chunks_file.read_text(encoding="utf-8"))


@st.cache_data
def load_source_lookup():
    source = (PROJECT_DIR / "t8.shakespeare.txt").read_text(
        encoding="utf-8", errors="replace"
    )
    compact_source = "".join(source.lower().split())
    compact_char_positions = array(
        "I",
        (
            index
            for index, character in enumerate(source)
            if not character.isspace()
        ),
    )

    heading_pattern = re.compile(
        r"(?m)^[ \t]*("
        r"THE (?:TRAGEDY|COMEDY|HISTORY|LIFE) OF [^\r\n]+"
        r"|ALLS WELL THAT ENDS WELL"
        r"|THE FIRST PART OF KING HENRY THE [IVX]+"
        r"|THE SECOND PART OF KING HENRY THE [IVX]+"
        r"|THE THIRD PART OF KING HENRY THE [IVX]+"
        r"|KING HENRY [IVX]+"
        r"|THE PHOENIX AND THE TURTLE"
        r"|THE TEMPEST"
        r"|A MIDSUMMER NIGHT'S DREAM"
        r"|TWELFTH NIGHT"
        r"|MUCH ADO ABOUT NOTHING"
        r"|AS YOU LIKE IT"
        r"|MEASURE FOR MEASURE"
        r"|THE MERCHANT OF VENICE"
        r"|THE COMEDY OF ERRORS"
        r"|LOVE'S LABOUR'S LOST"
        r"|THE TWO GENTLEMEN OF VERONA"
        r"|THE MERRY WIVES OF WINDSOR"
        r"|THE TAMING OF THE SHREW"
        r"|THE WINTER'S TALE"
        r"|THE TEMPEST"
        r"|KING LEAR"
        r"|MACBETH"
        r"|OTHELLO"
        r"|CYMBELINE"
        r"|PERICLES,?[^\r\n]*"
        r"|TITUS ANDRONICUS"
        r"|TIMON OF ATHENS"
        r"|CORIOLANUS"
        r"|JULIUS CAESAR"
        r"|ANTONY AND CLEOPATRA"
        r"|ROMEO AND JULIET"
        r"|HAMLET"
        r")[\r\n]*$"
    )
    headings = [
        (match.start(), re.sub(r"\s+", " ", match.group(1).strip()))
        for match in heading_pattern.finditer(source)
    ]
    return compact_source, compact_char_positions, headings


def get_play_title(document):
    compact_source, compact_char_positions, headings = load_source_lookup()
    compact_document = "".join(document.lower().split())
    if len(compact_document) < 20:
        return "Unknown"

    positions = []
    window_starts = (0, len(compact_document) // 3, len(compact_document) // 2)
    for start in window_starts:
        prefix = compact_document[start:start + 180]
        position = compact_source.find(prefix)
        if position >= 0:
            positions.append(position)

    if not positions:
        return "Unknown"

    compact_position = max(positions)
    source_position = compact_char_positions[min(compact_position, len(compact_char_positions) - 1)]
    preceding = [heading for heading in headings if heading[0] <= source_position]
    if not preceding:
        return "Unknown"
    title = preceding[-1][1]
    if title == "ALLS WELL THAT ENDS WELL":
        return "ALL'S WELL THAT ENDS WELL"
    return title


def ask_ollama(prompt, model_name, num_ctx=32768):
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(
            {
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "think": False,
                "options": {
                    "num_ctx": num_ctx,
                },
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
    candidate_keys = set()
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
        candidate_keys.add(str(chunk_id))

    query_terms = set(tokenize(question))
    lexical_candidates = []
    for chunk in load_chunk_records():
        chunk_id = str(chunk["id"])
        document = chunk["text"]
        if chunk_id in candidate_keys or not document:
            continue
        document_terms = set(tokenize(document))
        if not query_terms:
            continue
        overlap = len(query_terms & document_terms) / len(query_terms)
        rare_term_matches = sum(
            1
            for term in query_terms
            if len(term) >= 7 and term in document_terms
        )
        if overlap >= 0.20 or rare_term_matches:
            lexical_candidates.append(
                (
                    chunk_id,
                    overlap + (0.25 * rare_term_matches),
                    document,
                )
            )

    lexical_candidates.sort(key=lambda item: item[1], reverse=True)
    for chunk_id, lexical_score, document in lexical_candidates[:50]:
        candidates.append((chunk_id, 1.0 - lexical_score, document))
        candidate_keys.add(chunk_id)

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
            "play": get_play_title(candidates[index][2]),
            "score": float(combined_scores[index]),
        }
        for index in selected
    ]


def format_recent_conversation(recent_messages):
    return "\n".join(
        f"{message['role'].title()}: {message['content']}"
        for message in recent_messages[-4:]
    )


def build_grounded_prompt(question, retrieved_chunks, recent_messages):
    context = "\n\n".join(
        f"[Chunk {chunk['id']}; Play: {chunk.get('play', 'Unknown')}]\n{chunk['document']}"
        for chunk in retrieved_chunks
    )
    conversation = format_recent_conversation(recent_messages)

    return f"""Answer using only the supplied retrieved context.

Return either:
1. A complete or partial answer supported by the context, or
2. Only "Insufficient context." if no answer can be supported.

Rules:
- For partial answers, identify which requested subparts are supported and which are not; do not append "Insufficient context." to an otherwise answered response.
- Cite relevant chunk IDs, for example "(Chunk 1673)".
- Repeat full names for ambiguous people/objects instead of using "who" or "it" when antecedents may be confused.
- Never put words in quotation marks unless those exact characters appear consecutively in a retrieved chunk.
- If quoting, copy the retrieved text exactly; do not use words from the question or paraphrase inside quotation marks.
- For aggregate/cross-play questions, enumerate only supported plays and state when corpus coverage may be incomplete.
- Do not invent acts, scenes, speakers, facts, or quotations.
- Recent conversation may clarify pronouns, but it is not evidence.

Question:
{question}

Recent conversation:
{conversation or "None"}

Context:
{context}
"""


def build_document_informed_prompt(question, retrieved_chunks, recent_messages):
    context = "\n\n".join(
        f"[Chunk {chunk['id']}; Play: {chunk.get('play', 'Unknown')}]\n{chunk['document']}"
        for chunk in retrieved_chunks
    )
    conversation = format_recent_conversation(recent_messages)

    return f"""Answer the question using general knowledge and the supplied document context.

Rules:
- Distinguish claims supported by retrieved chunks from general knowledge.
- Repeat full names for ambiguous people/objects instead of using "who" or "it" when antecedents may be confused.
- Never put words in quotation marks unless those exact characters appear consecutively in a retrieved chunk.
- If quoting, copy the retrieved text exactly; do not use words from the question or paraphrase inside quotation marks.
- Do not cite a chunk unless its text supports the claim.
- For creative requests, create original text and do not present it as authentic Shakespeare.
- State uncertainty or incomplete coverage rather than inventing details.
- Do not append "Insufficient context." after an otherwise complete answer.

Question:
{question}

Recent conversation:
{conversation or "None"}

Retrieved document context:
{context or "No relevant chunks retrieved."}
"""


def build_creative_prompt(question, recent_messages):
    conversation = format_recent_conversation(recent_messages)
    return f"""You are a Shakespeare-inspired creative writing assistant.

Use your general language and literary knowledge to answer the request.
The supplied Shakespeare corpus is not being used in this mode.

Rules:
- Create original text unless the user asks for analysis.
- Do not copy or closely paraphrase a long passage from an existing work.
- Do not present new writing as authentic Shakespeare.
- Keep invented names, plot events, quotations, settings, and speakers clearly identified as original.
- If the request asks for analysis of a specific play or passage, use established general knowledge and state uncertainty when facts cannot be verified.
- Answer the request directly and concisely.

Question:
{question}

Recent conversation:
{conversation or "None"}
"""


st.set_page_config(page_title="Shakespeare RAG", page_icon="📖", layout="wide")
st.title("📖 Shakespeare RAG")
st.caption("Ask grounded questions, document-informed questions, or use general creative capabilities.")

with st.sidebar:
    st.header("Settings")
    model_name = st.text_input("Ollama model", value=DEFAULT_MODEL_NAME)
    answer_mode = st.radio(
        "Answer mode",
        (
            "Grounded answer",
            "Document-informed",
            "Creative only",
        ),
        help=(
            "Grounded answer uses only retrieved corpus text. "
            "Document-informed allows general model knowledge with retrieved context. "
            "Creative only does not retrieve or require corpus text."
        ),
    )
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
                        f"retrieval score {chunk['score']:.3f} · "
                        f"{chunk.get('play', 'Unknown')}"
                    )
                    st.write(chunk["document"])

question = st.chat_input("Ask about Shakespeare...")

def needs_broad_retrieval(question):
    lowered = question.lower()
    broad_terms = (
        "every play",
        "all plays",
        "how many plays",
        "which plays",
        "list every",
        "trace ",
        "from the moment",
        "where does",
        "zero prose",
    )
    return any(term in lowered for term in broad_terms)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    try:
        retrieved_chunks = []
        if answer_mode != "Creative only":
            embedding_model = load_embedding_model()
            collection = load_collection()
            broad_retrieval = needs_broad_retrieval(question)
            retrieved_chunks = retrieve_chunks(
                question,
                embedding_model,
                collection,
                final_count=15 if broad_retrieval else 5,
            )

        with st.chat_message("assistant"):
            spinner_text = (
                "Generating answer..."
                if answer_mode == "Creative only"
                else "Retrieving sources and generating answer..."
            )
            with st.spinner(spinner_text):
                recent_messages = [
                    message
                    for message in st.session_state.messages[:-1]
                    if message["role"] in {"user", "assistant"}
                ]
                if answer_mode == "Grounded answer" and not retrieved_chunks:
                    answer = "Insufficient context."
                elif answer_mode == "Creative only":
                    prompt = build_creative_prompt(question, recent_messages)
                    answer = ask_ollama(prompt, model_name.strip() or DEFAULT_MODEL_NAME)
                elif answer_mode == "Document-informed":
                    prompt = build_document_informed_prompt(
                        question, retrieved_chunks, recent_messages
                    )
                    answer = ask_ollama(prompt, model_name.strip() or DEFAULT_MODEL_NAME)
                else:
                    prompt = build_grounded_prompt(
                        question, retrieved_chunks, recent_messages
                    )
                    answer = ask_ollama(prompt, model_name.strip() or DEFAULT_MODEL_NAME)

                st.markdown(answer)
                if retrieved_chunks:
                    with st.expander("Retrieved chunks"):
                        for chunk in retrieved_chunks:
                            st.markdown(
                                f"**Chunk {chunk['id']}** · "
                                f"retrieval score {chunk['score']:.3f} · "
                                f"{chunk.get('play', 'Unknown')}"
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
        try:
            error_body = error.read().decode("utf-8", errors="replace").strip()
        except Exception:
            error_body = ""
        detail = f" — {error_body}" if error_body else ""
        st.error(f"Ollama returned HTTP {error.code}: {error.reason}{detail}")
    except urllib.error.URLError:
        st.error(
            "Cannot reach Ollama at 127.0.0.1:11434. "
            "Start the Ollama app/service and verify the selected model."
        )
    except Exception as error:
        st.error(f"The RAG request failed: {error}")
