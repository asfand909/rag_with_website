import google.generativeai as genai
from config import GEMINI_API_KEY, GEMINI_EMBED_MODEL

genai.configure(api_key=GEMINI_API_KEY)

def embed_chunks(chunks: list[dict]) -> list[dict]:
    embedded = []
    for chunk in chunks:
        emb = genai.embed_content(
            model=GEMINI_EMBED_MODEL,
            content=chunk["content"]
        )
        chunk["embedding"] = emb["embedding"]
        embedded.append(chunk)
    return embedded
