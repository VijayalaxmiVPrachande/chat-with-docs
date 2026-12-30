import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from app.llm import llm
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

load_dotenv()

NO_ANSWER = "I don't know based on this document."
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "0.45"))

prompt_template = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant that answers questions about a document.

Rules:
- Answer ONLY using the context.
- If the answer is not in the context, reply exactly: "I don't know based on this document."
- Mention the page number(s) you used, like (Page 2).
- Keep the answer clear and short.
- If the user asks for a simple explanation, use everyday words and avoid technical terms."""),
    ("human", """Context:
{context}

Question: {question}"""),
])


chain = prompt_template | llm | StrOutputParser()


def generate_answer(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[Page {c['page']}]\n{c['text']}" for c in chunks
    )
    return chain.invoke({"context": context, "question": question})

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
rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", """Rewrite the user's latest question so it makes sense without the chat history.
Keep requests such as "in simple words". Do not answer it.
If it is already clear, return it unchanged. Return only the question."""),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

rewrite_chain = rewrite_prompt | llm | StrOutputParser()


def rewrite_question(question: str, history: list[dict]) -> str:
    if not history:
        return question
    result = rewrite_chain.invoke({"history": history, "question": question})
    return str(result)