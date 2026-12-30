import os
from dotenv import load_dotenv  # pyright: ignore[reportMissingImports]
from langchain_google_genai import (  # pyright: ignore[reportMissingImports]
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY is missing. Add it to backend/.env")

llm = ChatGoogleGenerativeAI(model=MODEL, api_key=API_KEY, max_retries=3)
embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, api_key=API_KEY)


def ask_gemini(prompt: str) -> str:
    return llm.invoke(prompt).text