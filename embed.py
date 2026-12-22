import ollama
import chromadb
from pypdf import PdfReader

reader = PdfReader("attention.pdf")
text = ""
for page in reader.pages:
    text += page.extract_text() + "\n"

chunk_size = 800
overlap = 100
chunks = []
start = 0
while start < len(text):
    chunks.append(text[start:start + chunk_size])
    start += chunk_size - overlap

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection("lectures")

for i, chunk in enumerate(chunks):
    result = ollama.embed(model="nomic-embed-text", input=chunk)
    collection.add(
        ids=[str(i)],
        documents=[chunk],
        embeddings=result["embeddings"],
    )

print("Stored", collection.count(), "chunks")