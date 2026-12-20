import os
import time
from dotenv import load_dotenv  # pyright: ignore[reportMissingImports]
from google import genai
from google.genai import types  # pyright: ignore[reportMissingImports]

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY is missing. Add it to backend/.env")

client = genai.Client(api_key=API_KEY)


def ask_gemini(prompt: str, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
            )
            return response.text
        except Exception as e:
            if "503" in str(e) and attempt < retries - 1:
                time.sleep(2 ** attempt)  # wait 1s, then 2s
                continue
            raise

def embed_texts(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT", batch_size: int = 50) -> list[list[float]]:
    vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend(e.values for e in result.embeddings)
    return vectors
