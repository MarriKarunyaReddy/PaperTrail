import ollama
import chromadb

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("lectures")

question = input("Enter your question: ")
q = ollama.embed(model="nomic-embed-text", input=question)

results = collection.query(query_embeddings=q["embeddings"], n_results=4)
context = "\n\n".join(results["documents"][0])

prompt = (
    "Answer the question using only the notes below. "
    "If the notes don't contain the answer, say so.\n\n"
    f"Notes:\n{context}\n\nQuestion: {question}"
)

reply = ollama.chat(
    model="llama3.2",
    messages=[{"role": "user", "content": prompt}],
)
print(reply["message"]["content"])