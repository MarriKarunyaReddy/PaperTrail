import base64
import hashlib
import os
import chromadb
import ollama
import pymupdf
from pypdf import PdfReader

PDF_FOLDER = "pdfs"
CHUNK_SIZE = 800
OVERLAP = 100
BATCH_SIZE = 32

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection("lectures")


def chunk_text(text, overlap=OVERLAP):
    chunks = []
    start = 0
    step = max(1, CHUNK_SIZE - overlap)
    while start < len(text):
        chunk = text[start:start + CHUNK_SIZE].strip()
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks


import json


def page_likely_has_visual(page):
    if page.get_images():
        return True
    drawings = page.get_drawings()
    big_rects = 0
    for d in drawings:
        rect = d.get("rect")
        if rect and rect.width > 40 and rect.height > 40:
            big_rects += 1
    return big_rects >= 3


def describe_diagrams(doc, filename):
    diagram_docs = []
    for page_number, page in enumerate(doc, start=1):
        if not page_likely_has_visual(page):
            continue

        pix = page.get_pixmap(dpi=120)
        image = base64.b64encode(pix.tobytes("png")).decode()
        reply = ollama.chat(
            model="gemma3:4b",
            format="json",
            options={"temperature": 0},
            messages=[{
                "role": "user",
                "content": (
                    "Return JSON only: {\"has_diagram\": true/false, \"description\": \"...\"}. "
                    "Set has_diagram to true ONLY if there is an actual figure, chart, plot, "
                    "architecture diagram, or data table—not plain text, headers, borders, or references. "
                    "If false, set description to \"\"."
                ),
                "images": [image],
            }],
        )
        raw = reply["message"]["content"].strip()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue

        desc = (data.get("description") or "").strip()
        if not data.get("has_diagram") or not desc:
            continue

        diagram_docs.append((
            page_number,
            f"[Diagram on page {page_number} of {filename}] {desc}",
        ))
        print("  Described diagram on page", page_number)
    return diagram_docs

def add_batched(ids, documents, metadatas, file_hash):
    for i in range(0, len(documents), BATCH_SIZE):
        batch_docs = documents[i:i + BATCH_SIZE]
        batch_ids = ids[i:i + BATCH_SIZE]
        batch_metas = metadatas[i:i + BATCH_SIZE]
        emb = ollama.embed(model="nomic-embed-text", input=batch_docs)
        collection.add(
            ids=batch_ids,
            documents=batch_docs,
            embeddings=emb["embeddings"],
            metadatas=batch_metas,
        )


for filename in sorted(os.listdir(PDF_FOLDER)):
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
    docs, metas, ids = [], [], []
    idx = 0

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        for chunk in chunk_text(page_text):
            docs.append(chunk)
            metas.append({"source": filename, "page": page_number, "kind": "text", "hash": file_hash})
            ids.append(f"{filename}-text-{idx}")
            idx += 1

    doc = pymupdf.open(path)
    for page_number, desc in describe_diagrams(doc, filename):
        docs.append(desc)
        metas.append({"source": filename, "page": page_number, "kind": "diagram", "hash": file_hash})
        ids.append(f"{filename}-diag-{idx}")
        idx += 1

    if not docs:
        print("Skipping", filename, "(no text found)")
        continue

    add_batched(ids, docs, metas, file_hash)
    print("Stored", len(docs), "chunks from", filename)

print("Total chunks:", collection.count())