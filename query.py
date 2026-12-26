import chromadb
import ollama

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("lectures")

VISUAL_KEYWORDS = ("diagram", "figure", "chart", "table", "plot", "image", "visualize")


def unpack(res):
    return list(zip(
        res["documents"][0],
        res["metadatas"][0],
        res["distances"][0],
    ))


while True:
    question = input("\nEnter your question (or type 'quit'): ")
    if question.strip().lower() == "quit":
        break

    q_emb = ollama.embed(model="nomic-embed-text", input=question)["embeddings"]
    wants_visual = any(k in question.lower() for k in VISUAL_KEYWORDS)

    text_res = collection.query(
        query_embeddings=q_emb,
        n_results=8,
        where={"kind": "text"},
    )
    items = unpack(text_res)

    if wants_visual:
        diag_res = collection.query(
            query_embeddings=q_emb,
            n_results=3,
            where={"kind": "diagram"},
        )
        items.extend(unpack(diag_res))

    items.sort(key=lambda x: x[2])
    items = items[:8]

    print("\n--- Chunks grabbed ---")
    for i, (doc, meta, dist) in enumerate(items, start=1):
        preview = doc[:120].replace("\n", " ")
        page = meta.get("page", "?")
        kind = meta.get("kind", "text")
        print(f"[{i}] {meta['source']} p.{page} ({kind}) | dist={dist:.2f} | {preview}...")

    context = "\n\n".join(
        f"[{m['source']} p.{m.get('page', '?')} | {m.get('kind', 'text')}]\n{d}"
        for d, m, _ in items
    )
    prompt = (
        "Answer using ONLY the notes below. Cite (source, p.X) for claims. "
        "Be careful not to confuse Encoder layers with Decoder layers. "
        "If the notes don't contain the answer, say so.\n\n"
        f"Notes:\n{context}\n\nQuestion: {question}"
    )

    reply = ollama.chat(model="llama3.2",options={"temperature": 0}, messages=[{"role": "user", "content": prompt}])
    print("\n--- Answer ---")
    print(reply["message"]["content"])

    sources = sorted({f"{m['source']} (p.{m.get('page', '?')})" for _, m, _ in items})
    print("\nSources searched:", ", ".join(sources))