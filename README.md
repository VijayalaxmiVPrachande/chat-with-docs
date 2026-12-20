# Chat with Your Documents

A RAG (Retrieval-Augmented Generation) web app. Upload a PDF, ask questions in plain English, and get answers **only from your document**, with the source pages shown. If the answer isn't in the document, the app says "I don't know".

<!-- Add 1-2 screenshots here: upload screen and chat screen -->

## Features

- PDF upload with page-by-page text extraction
- Overlapping chunking, embeddings, and vector search with ChromaDB
- Grounded answers from Gemini, with the retrieved chunks and page numbers shown under each answer
- Two layers of "I don't know" handling: a distance threshold in code, plus a strict prompt
- Summary questions use chunks spread across the whole document
- React chat UI with loading and error states

## How it works

**Indexing (on upload):**
PDF → extract text per page → split into chunks (800 characters, 150 overlap) → embed each chunk → store in ChromaDB with page metadata

**Answering (on each question):**
question → embed → retrieve nearest chunks (top 4) → if too far, answer "I don't know" → otherwise build a grounded prompt → Gemini → answer and sources

## Tech stack

- **Backend:** Python, FastAPI, pypdf, LangChain text splitters
- **AI:** Google Gemini API (chat and embeddings)
- **Vector database:** ChromaDB (local, persistent)
- **Frontend:** React (Vite)

## Project structure

```
chat-with-docs/
├── backend/
│   └── app/
│       ├── main.py          # API routes
│       ├── llm.py           # Gemini calls (chat and embeddings)
│       ├── pdf_utils.py     # PDF text extraction
│       ├── chunker.py       # text splitting
│       ├── vector_store.py  # ChromaDB storage and search
│       └── rag.py           # prompt, threshold, helpers
└── frontend/
    └── src/                 # React app (App.jsx, Chat.jsx, api.js)
```

## Run locally

**Backend**
```bash
cd backend
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```
Copy `.env.example` to `.env` and add your Gemini API key (free from Google AI Studio), then:
```bash
uvicorn app.main:app --reload
```

**Frontend**
```bash
cd frontend
npm install
```
Create `frontend/.env` with:
```
VITE_API_URL=http://127.0.0.1:8000
```
Then run `npm run dev` and open http://localhost:5173.

## API

| Endpoint | Purpose |
|---|---|
| `POST /upload` | Upload a PDF; returns `doc_id` |
| `POST /search` | Return the nearest chunks for a question |
| `POST /ask` | Answer a question with sources |
| `GET /health` | Health check |

## Design decisions

- **Page-by-page chunking** keeps the page number on every chunk, so sources are exact.
- **Distance threshold (`MAX_DISTANCE`)** blocks unrelated questions before calling the model. I tuned it by testing relevant and unrelated questions.
- **Retry with backoff** on Gemini 503 errors, and a clear message on 429 (free-tier quota).
- **Summary questions** skip search and send chunks spread evenly across the document, because top-k retrieval only sees a few spots.

## Known limitations

- Works with text PDFs only (no OCR for scanned PDFs).
- The free Gemini tier has a small daily request limit.
- Each question is answered independently (no chat memory).
- Uploaded documents are never deleted from ChromaDB.

## Possible improvements

Chat history with query rewriting, hybrid search (keywords and vectors), re-ranking, an evaluation set of test questions, support for DOCX/TXT/HTML, and streaming answers.