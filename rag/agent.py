import os
from dotenv import load_dotenv

from langchain.agents import initialize_agent, Tool
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_google_genai import ChatGoogleGenerativeAI

from database import load_vectorstore, refresh_vectorstore  # ✅ root import

# Load environment variables
load_dotenv()

# Check API key
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("❌ GEMINI_API_KEY is missing! Please add it to your .env file.")

# Gemini LLM (LangChain wrapper)
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-pro",  # ✅ stable model
    google_api_key=api_key,
    temperature=0
)

print(f"✅ Using Gemini model: {llm.model}")

# Load FAISS retriever
vectorstore = load_vectorstore()
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# QA Chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    return_source_documents=True,
)

# Tools
tools = [
    Tool(
        name="Hubcom KnowledgeBase",
        func=lambda q: qa_chain.run(q),
        description="Answer queries from hubcom.co content",
    ),
    Tool(
        name="Refresh Hubcom Data",
        func=lambda _: refresh_vectorstore(),
        description="Re-scrape hubcom.co and update the knowledge base",
    ),
]

# Prompt
prompt = PromptTemplate(
    input_variables=["question"],
    template="""
You are an assistant that ONLY answers from hubcom.co.
- If the answer exists → respond with it.
- If missing → say "Not available on hubcom.co".
- If user asks for update → call 'Refresh Hubcom Data'.

Question: {question}
Answer:
""",
)

# Agent
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent="zero-shot-react-description",
    verbose=True,
)
