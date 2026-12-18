from pathlib import Path


TEXT_FILE = Path("t8.shakespeare.txt")

# Read the text file. "replace" prevents one unusual character from crashing the program.
text = TEXT_FILE.read_text(encoding="utf-8", errors="replace")

print("Document loaded successfully!")
print(f"Character count: {len(text):,}")
print(f"Word count: {len(text.split()):,}")
print("\n--- First 1,000 characters ---")
print(text[:1000])

import json

# Approximate chunks using words. We will use a real token counter later.
WORDS_PER_CHUNK = 700
OVERLAP_WORDS = 100

words = text.split()
chunks = []
start_word = 0
chunk_id = 1

while start_word < len(words):
    end_word = min(start_word + WORDS_PER_CHUNK, len(words))
    chunk_text = " ".join(words[start_word:end_word])

    chunks.append({
        "id": chunk_id,
        "text": chunk_text,
        "word_count": len(chunk_text.split()),
        "start_word": start_word,
        "end_word": end_word,
    })

    if end_word == len(words):
        break

    start_word += WORDS_PER_CHUNK - OVERLAP_WORDS
    chunk_id += 1

print(f"\nNumber of chunks created: {len(chunks):,}")

# Save chunks so embeddings and retrieval can use them later.
with open("chunks.json", "w", encoding="utf-8") as file:
    json.dump(chunks, file, ensure_ascii=False, indent=2)

print("Chunks saved to chunks.json")

print("\n--- First five chunks ---")

for chunk in chunks[:5]:
    preview = chunk["text"][:500]
    print(
        f"\n===== CHUNK {chunk['id']} "
        f"({chunk['word_count']} words) ====="
    )
    print(preview)
    print("...")
