import json
from pathlib import Path

import tiktoken


TEXT_FILE = Path("t8.shakespeare.txt")
OUTPUT_FILE = Path("chunks_tokens.json")

CHUNK_TOKENS = 220
OVERLAP_TOKENS = 40

text = TEXT_FILE.read_text(encoding="utf-8", errors="replace")

encoding = tiktoken.get_encoding("cl100k_base")
tokens = encoding.encode(text, disallowed_special=())

chunks = []
start_token = 0
chunk_id = 1
step = CHUNK_TOKENS - OVERLAP_TOKENS

while start_token < len(tokens):
    end_token = min(start_token + CHUNK_TOKENS, len(tokens))
    chunk_tokens = tokens[start_token:end_token]
    chunk_text = encoding.decode(chunk_tokens)

    chunks.append({
        "id": chunk_id,
        "text": chunk_text,
        "token_count": len(chunk_tokens),
        "start_token": start_token,
        "end_token": end_token,
    })

    if end_token == len(tokens):
        break

    start_token += step
    chunk_id += 1

with OUTPUT_FILE.open("w", encoding="utf-8") as file:
    json.dump(chunks, file, ensure_ascii=False, indent=2)

print(f"Document tokens: {len(tokens):,}")
print(f"Chunks created: {len(chunks):,}")
print(f"Saved to: {OUTPUT_FILE}")

for chunk in chunks[:5]:
    print(
        f"\nCHUNK {chunk['id']} "
        f"| tokens: {chunk['token_count']} "
        f"| range: {chunk['start_token']}–{chunk['end_token']}"
    )
    print(chunk["text"][:300].replace("\n", " "))
    print("...")