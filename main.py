# gemini_agentic_rag.py

import os
import time
from urllib.parse import urlparse
from dotenv import load_dotenv
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# Load Gemini API Key & Model Name
# ----------------------------
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")  # default

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found! Please set it in .env")

valid_models = {"gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.5-flash-lite"}
if GEMINI_MODEL not in valid_models:
    raise ValueError(f"Invalid GEMINI_MODEL '{GEMINI_MODEL}'. Choose from: {valid_models}")

genai.configure(api_key=GEMINI_API_KEY)

# ----------------------------
# Document class
# ----------------------------
class Document:
    def __init__(self, page_content, metadata=None):
        self.page_content = page_content
        self.metadata = metadata or {}

# ----------------------------
# Custom Vector Store
# ----------------------------
class CustomVectorStore:
    def __init__(self, embedding_model_name="all-MiniLM-L6-v2"):
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.documents = []
        self.embeddings = None
        
    def add_documents(self, documents):
        self.documents.extend(documents)
        texts = [d.page_content for d in self.documents]
        self.embeddings = self.embedding_model.encode(texts)
        
    def similarity_search(self, query, k=3):
        if not self.documents or self.embeddings is None:
            return []
        q_emb = self.embedding_model.encode([query])
        sims = cosine_similarity(q_emb, self.embeddings)[0]
        idxs = np.argsort(sims)[::-1][:k]
        return [{"document": self.documents[i], "score": sims[i]} for i in idxs]
    
    def save_local(self, path):
        with open(path, "wb") as f:
            pickle.dump({
                "docs": [(d.page_content, d.metadata) for d in self.documents],
                "embeds": self.embeddings
            }, f)
    
    @classmethod
    def load_local(cls, path):
        store = cls()
        with open(path, "rb") as f:
            data = pickle.load(f)
        store.documents = [Document(c, m) for c, m in data["docs"]]
        store.embeddings = data["embeds"]
        return store

# ----------------------------
# Gemini RAG Agent
# ----------------------------
class GeminiRAGAgent:
    def __init__(self, vectorstore, model_name=GEMINI_MODEL):
        self.vectorstore = vectorstore
        self.model = genai.GenerativeModel(model_name)
        
    def run(self, query):
        results = self.vectorstore.similarity_search(query, k=3)
        if not results:
            return "No relevant information found."
        
        parts = [r["document"].page_content[:1000] for r in results]
        sources = {r["document"].metadata.get("source", "Unknown") for r in results}
        prompt = (
            "Based on the following context, answer the question clearly. "
            "If the answer cannot be found, say so.\n\n"
            f"Context:\n\n{'---\n\n'.join(parts)}\n\nQuestion: {query}\n"
        )
        try:
            response = self.model.generate_content(prompt)
            answer = response.text
            return f"{answer}\n\nSources:\n" + "\n".join(f"- {s}" for s in sources)
        except Exception as e:
            return f"Error generating response: {str(e)}"

# ----------------------------
# Selenium Scraper
# ----------------------------
def init_browser():
    opts = Options()
    opts.add_argument("--ignore-certificate-errors")
    opts.add_argument("--ignore-ssl-errors")
    opts.add_argument("--headless")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    return webdriver.Chrome(options=opts)

def scrape_page(driver, url):
    driver.get(url)
    time.sleep(2)
    return driver.find_element(By.TAG_NAME, "body").text

def get_internal_links(driver, base_url):
    return {
        a.get_attribute("href").split("#")[0]
        for a in driver.find_elements(By.TAG_NAME, "a")
        if a.get_attribute("href") and urlparse(a.get_attribute("href")).netloc == urlparse(base_url).netloc
    }

def crawl_website(base_url, max_pages=50):
    driver = init_browser()
    try:
        to_visit, visited, docs = {base_url}, set(), []
        while to_visit and len(visited) < max_pages:
            url = to_visit.pop()
            if url in visited:
                continue
            print(f"Scraping {url} ({len(visited)+1}/{max_pages})")
            try:
                text = scrape_page(driver, url)
                if text.strip():
                    docs.append(Document(text, {"source": url}))
                visited.add(url)
                to_visit |= get_internal_links(driver, base_url) - visited
            except Exception as e:
                print(f"Failed: {url} -> {e}")
        return docs
    finally:
        driver.quit()

# ----------------------------
# Vector Store Handling
# ----------------------------
def build_vectorstore(base_url):
    print("Starting crawl...")
    docs = crawl_website(base_url)
    if not docs:
        raise RuntimeError("No documents scraped.")
    print(f"Embedding {len(docs)} documents...")
    vs = CustomVectorStore()
    vs.add_documents(docs)
    vs.save_local("gemini_vectorstore.pkl")
    print("Vectorstore saved.")
    return vs

def load_vectorstore(base_url):
    if os.path.exists("gemini_vectorstore.pkl"):
        try:
            vs = CustomVectorStore.load_local("gemini_vectorstore.pkl")
            print("Loaded existing vectorstore.")
            return vs
        except Exception as e:
            print(f"Load failed: {e}. Rebuilding.")
    return build_vectorstore(base_url)

# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    BASE = "https://hubcom.co/"
    try:
        print(f"Testing Gemini model: {GEMINI_MODEL}")
        test = genai.GenerativeModel(GEMINI_MODEL).generate_content("Hello test.")
        print("Success! API key and model are valid.")
    except Exception as e:
        raise RuntimeError(f"Model test failed: {e}")

    vs = load_vectorstore(BASE)
    agent = GeminiRAGAgent(vs, model_name=GEMINI_MODEL)

    print("\nAgent ready. Type 'exit' to quit.")
    while True:
        q = input("\nQuestion: ").strip()
        if q.lower() == "exit":
            break
        print("\nAnswer:")
        print(agent.run(q))
