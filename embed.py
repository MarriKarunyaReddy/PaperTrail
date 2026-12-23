import os
import hashlib
import ollama
import chromadb
from pypdf import PdfReader

PDF_FOLDER = "pdfs"
CHUNK_SIZE = 800
OVERLAP = 100

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection("lectures")


def chunk_text(text):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + CHUNK_SIZE])
        start += CHUNK_SIZE - OVERLAP
    return chunks


for filename in os.listdir(PDF_FOLDER):
    if not filename.lower().endswith(".pdf"):
        continue

    path = os.path.join(PDF_FOLDER, filename)
    with open(path, "rb") as f:
        file_hash = hashlib.md5(f.read()).hexdigest()

    already = collection.get(where={"source": filename}, limit=1)
    if already["ids"]:
        if already["metadatas"][0].get("hash") == file_hash:
            print("Skipping", filename, "(unchanged)")
            continue
        collection.delete(where={"source": filename})
        print("Re-embedding", filename, "(file changed)")

    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"

    chunks = chunk_text(text)
    if not chunks:
        print("Skipping", filename, "(no text found)")
        continue

    result = ollama.embed(model="nomic-embed-text", input=chunks)
    collection.add(
        ids=[f"{filename}-{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=result["embeddings"],
        metadatas=[{"source": filename, "hash": file_hash} for _ in chunks],
    )
    print("Stored", len(chunks), "chunks from", filename)

print("Total chunks:", collection.count())