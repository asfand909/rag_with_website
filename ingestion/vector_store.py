import faiss
import numpy as np
import pickle
from config import VECTOR_DB_PATH

def init_vector_store(d=768):  # embedding dim
    index = faiss.IndexFlatL2(d)
    return index

def add_documents(index, chunks: list[dict]):
    embeddings = [c["embedding"] for c in chunks]
    vectors = np.array(embeddings).astype("float32")
    ids = np.arange(len(chunks))
    index.add(vectors)
    with open("chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)
    faiss.write_index(index, VECTOR_DB_PATH)

def load_vector_store():
    index = faiss.read_index(VECTOR_DB_PATH)
    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    return index, chunks
