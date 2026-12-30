import uuid
from fastapi import FastAPI, HTTPException, UploadFile, File  # pyright: ignore[reportMissingImports]
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from app.chunker import chunk_pages
from app.llm import ask_gemini
from app.pdf_utils import extract_pages
from app.rag import format_sources, is_no_answer, NO_ANSWER
from app.vector_store import add_chunks, search_chunks
from app.graph import graph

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
        result = graph.invoke({
            "doc_id": req.doc_id,
            "question": req.question,
            "history": [m.model_dump() for m in req.history],
        })
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Request failed: {e}")

    if not result["chunks"]:
        raise HTTPException(status_code=404, detail="Document not found. Please upload it again.")

    answer = result["answer"]
    sources = [] if is_no_answer(answer) else format_sources(result["chunks"])

    return {
        "answer": NO_ANSWER if is_no_answer(answer) else answer,
        "sources": sources,
        "best_distance": result["best_distance"],
    }