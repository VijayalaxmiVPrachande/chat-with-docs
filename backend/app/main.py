import uuid
from fastapi import FastAPI, HTTPException , UploadFile, File # pyright: ignore[reportMissingImports]
from pydantic import BaseModel
from app.chunker import chunk_pages
from app.rag import build_prompt, format_sources, is_no_answer, NO_ANSWER, MAX_DISTANCE, is_summary_question, pick_spread
from fastapi.middleware.cors import CORSMiddleware
from app.llm import ask_gemini, embed_texts
from app.vector_store import add_chunks, search_chunks, get_all_chunks
from app.pdf_utils import extract_pages

app = FastAPI(title="Chat With Your Documents")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)
class PromptRequest(BaseModel):
    prompt: str


class PromptResponse(BaseModel):
    answer: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/test-llm", response_model=PromptResponse)
def test_llm(req: PromptRequest):
    try:
        answer = ask_gemini(req.prompt)
        return PromptResponse(answer=answer)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Gemini call failed: {e}")


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

    file_bytes = await file.read()

    try:
        pages = extract_pages(file_bytes)
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read this PDF.")

    if not pages:
        raise HTTPException(
            status_code=422,
            detail="No text found. This may be a scanned PDF.",
        )

    chunks = chunk_pages(pages)

    try:
        vectors = embed_texts([c["text"] for c in chunks])
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Embedding failed: {e}")

    doc_id = str(uuid.uuid4())
    add_chunks(doc_id, file.filename, chunks, vectors)

    return {
        "doc_id": doc_id,
        "filename": file.filename,
        "pages_with_text": len(pages),
        "total_chunks": len(chunks),
        "vector_size": len(vectors[0]),
    }

class SearchRequest(BaseModel):
    doc_id: str
    question: str


@app.post("/search")
def search_doc(req: SearchRequest):
    try:
        query_vector = embed_texts([req.question], task_type="RETRIEVAL_QUERY")[0]
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Embedding failed: {e}")

    return {"results": search_chunks(req.doc_id, query_vector)}

class AskRequest(BaseModel):
    doc_id: str
    question: str


@app.post("/ask")
def ask(req: AskRequest):
    if is_summary_question(req.question):
        chunks = pick_spread(get_all_chunks(req.doc_id), limit=12)
        best_distance = None
    else:
        try:
            query_vector = embed_texts([req.question], task_type="RETRIEVAL_QUERY")[0]
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Embedding failed: {e}")

        chunks = search_chunks(req.doc_id, query_vector, top_k=4)
        best_distance = chunks[0]["distance"] if chunks else None

        if chunks and best_distance > MAX_DISTANCE:
            return {"answer": NO_ANSWER, "sources": [], "best_distance": best_distance}

    if not chunks:
        raise HTTPException(status_code=404, detail="Document not found. Please upload it again.")

    prompt = build_prompt(req.question, chunks)

    try:
        answer = ask_gemini(prompt)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Gemini call failed: {e}")

    if is_no_answer(answer):
        return {"answer": NO_ANSWER, "sources": [], "best_distance": best_distance}

    return {
        "answer": answer,
        "sources": format_sources(chunks),
        "best_distance": best_distance,
    }