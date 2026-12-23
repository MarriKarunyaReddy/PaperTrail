import ollama
import chromadb

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("lectures")

while True:
    question = input("\nEnter your question (or type 'quit'): ")
    if question.strip().lower() == "quit":
        break

    q = ollama.embed(model="nomic-embed-text", input=question)
    results = collection.query(query_embeddings=q["embeddings"], n_results=4)

    print("\n--- Chunks grabbed ---")
    for i, (doc, dist) in enumerate(zip(results["documents"][0], results["distances"][0]), start=1):
        preview = doc[:120].replace("\n", " ")
        print(f"[{i}] distance={dist:.2f} | {preview}...")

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
    print("\n--- Answer ---")
    print(reply["message"]["content"])