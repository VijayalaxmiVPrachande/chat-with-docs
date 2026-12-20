import os
from dotenv import load_dotenv

load_dotenv()

NO_ANSWER = "I don't know based on this document."
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "0.45"))

def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[Page {c['page']}]\n{c['text']}" for c in chunks
    )

    return f"""You are a helpful assistant that answers questions about a document.

Rules:
- Answer ONLY using the context below.
- If the answer is not in the context, reply exactly: "I don't know based on this document."
- Mention the page number(s) you used, like (Page 2).
- Keep the answer clear and short.

Context:
{context}

Question: {question}

Answer:"""

def is_no_answer(answer: str) -> bool:
    cleaned = answer.strip().lower().replace("’", "'")
    return cleaned.startswith("i don't know")


def format_sources(chunks: list[dict]) -> list[dict]:
    return [
        {
            "page": c["page"],
            "snippet": c["text"][:300].strip(),
            "distance": c["distance"],
        }
        for c in chunks
    ]

SUMMARY_WORDS = (
    "summary", "summarize", "summarise", "overview",
    "what is this document about", "what is this pdf about",
    "main points", "key points",
)


def is_summary_question(question: str) -> bool:
    q = question.lower()
    return any(word in q for word in SUMMARY_WORDS)


def pick_spread(chunks: list[dict], limit: int = 12) -> list[dict]:
    if len(chunks) <= limit:
        return chunks
    step = len(chunks) / limit
    return [chunks[int(i * step)] for i in range(limit)]