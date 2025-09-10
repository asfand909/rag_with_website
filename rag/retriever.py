import numpy as np
import faiss
from ingestion.vector_store import load_vector_store
import google.generativeai as genai
from config import GEMINI_API_KEY, GEMINI_EMBED_MODEL

genai.configure(api_key=GEMINI_API_KEY)

def embed_query(query: str):
    emb = genai.embed_content(
        model=GEMINI_EMBED_MODEL,
        content=query
    )
    return np.array(emb["embedding"]).astype("float32")

def retrieve_docs(query: str, k=2):
    index, chunks = load_vector_store()
    query_emb = embed_query(query).reshape(1, -1)
    D, I = index.search(query_emb, k)
    results = [chunks[i] for i in I[0]]
    return results
