import chromadb

chroma_client = chromadb.PersistentClient(path="chroma_db")

collection = chroma_client.get_or_create_collection(
    name="documents",
    metadata={"hnsw:space": "cosine"},
)


def add_chunks(doc_id: str, filename: str, chunks: list[dict], vectors: list[list[float]]):
    collection.add(
        ids=[f"{doc_id}-{c['chunk_id']}" for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=vectors,
        metadatas=[
            {"doc_id": doc_id, "filename": filename, "page": c["page"]}
            for c in chunks
        ],
    )


def search_chunks(doc_id: str, query_vector: list[float], top_k: int = 4) -> list[dict]:
    result = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        where={"doc_id": doc_id},
    )
    hits = []
    for text, meta, dist in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        hits.append({"text": text, "page": meta["page"], "distance": round(dist, 3)})
    return hits

def get_all_chunks(doc_id: str) -> list[dict]:
    result = collection.get(
        where={"doc_id": doc_id},
        include=["documents", "metadatas"],
    )
    chunks = []
    for id_, text, meta in zip(result["ids"], result["documents"], result["metadatas"]):
        chunks.append({
            "chunk_id": int(id_.rsplit("-", 1)[1]),
            "page": meta["page"],
            "text": text,
            "distance": 0.0,
        })
    chunks.sort(key=lambda c: c["chunk_id"])
    return chunks