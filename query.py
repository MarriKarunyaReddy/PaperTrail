import ollama
import chromadb

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("lectures")

question = input("Enter your question: ")
q = ollama.embed(model="nomic-embed-text", input=question)

results = collection.query(query_embeddings=q["embeddings"], n_results=3)

for doc in results["documents"][0]:
    print(doc)
    print("-----")