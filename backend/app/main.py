import uuid
from fastapi import FastAPI, HTTPException, UploadFile, File  # pyright: ignore[reportMissingImports]
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from app.chunker import chunk_pages
from app.rag import generate_answer, rewrite_question, format_sources, is_no_answer, NO_ANSWER, MAX_DISTANCE, is_summary_question, pick_spread
from app.llm import ask_gemini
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


class Message(BaseModel):
    role: str
    content: str


class QuestionRequest(BaseModel):
    doc_id: str
    question: str
    history: list[Message] = []

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/test-llm", response_model=PromptResponse)
def test_llm(req: PromptRequest):
    try:
        return PromptResponse(answer=ask_gemini(req.prompt))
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
        raise HTTPException(status_code=422, detail="No text found. This may be a scanned PDF.")

    chunks = chunk_pages(pages)
    doc_id = str(uuid.uuid4())

    try:
        add_chunks(doc_id, file.filename, chunks)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Embedding failed: {e}")

    return {
        "doc_id": doc_id,
        "filename": file.filename,
        "pages_with_text": len(pages),
        "total_chunks": len(chunks),
    }


@app.post("/search")
def search_doc(req: QuestionRequest):
    try:
        return {"results": search_chunks(req.doc_id, req.question)}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Search failed: {e}")


@app.post("/ask")
def ask(req: QuestionRequest):
    try:
        question = rewrite_question(req.question, [m.model_dump() for m in req.history])
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Gemini call failed: {e}")

    if is_summary_question(question):
        chunks = pick_spread(get_all_chunks(req.doc_id), limit=12)
        best_distance = None
    else:
        try:
            chunks = search_chunks(req.doc_id, question, top_k=4)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Search failed: {e}")

        best_distance = chunks[0]["distance"] if chunks else None
        

        if chunks and best_distance > MAX_DISTANCE:
            return {"answer": NO_ANSWER, "sources": [], "best_distance": best_distance}

    if not chunks:
        raise HTTPException(status_code=404, detail="Document not found. Please upload it again.")

    try:
        answer = generate_answer(question, chunks)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Gemini call failed: {e}")

    if is_no_answer(answer):
        return {"answer": NO_ANSWER, "sources": [], "best_distance": best_distance}

    return {
        "answer": answer,
        "sources": format_sources(chunks),
        "best_distance": best_distance,
    }