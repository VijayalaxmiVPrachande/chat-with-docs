from langchain_chroma import Chroma
from app.llm import embeddings
import time

store = Chroma(
    collection_name="documents",
    embedding_function=embeddings,
    persist_directory="chroma_db",
    collection_metadata={"hnsw:space": "cosine"},
)


def add_chunks(doc_id: str, filename: str, chunks: list[dict]):
    store.add_texts(
        texts=[c["text"] for c in chunks],
        metadatas=[
            {"doc_id": doc_id, "filename": filename, "page": c["page"]}
            for c in chunks
        ],
        ids=[f"{doc_id}-{c['chunk_id']}" for c in chunks],
    )


def search_chunks(doc_id: str, question: str, top_k: int = 4) -> list[dict]:
    for attempt in range(3):
        try:
            results = store.similarity_search_with_score(
                question, k=top_k, filter={"doc_id": doc_id}
            )
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)  # wait 1s, then 2s
    return [
        {"text": doc.page_content, "page": doc.metadata["page"], "distance": round(score, 3)}
        for doc, score in results
    ]

def get_all_chunks(doc_id: str) -> list[dict]:
    result = store.get(where={"doc_id": doc_id})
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