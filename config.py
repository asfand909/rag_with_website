import os
from dotenv import load_dotenv

load_dotenv()

# Gemini API Key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Model names
GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_EMBED_MODEL = "models/embedding-001"

# Vector DB settings
VECTOR_DB_PATH = "vector_store.faiss"
