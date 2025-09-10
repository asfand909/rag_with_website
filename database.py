import os
import time
from urllib.parse import urljoin, urlparse
from dotenv import load_dotenv
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.docstore.document import Document

load_dotenv()  # Load environment variables from .env

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found! Please set it in .env or environment variables.")

# ----------------------------
# Selenium Scraper
# ----------------------------
def init_browser():
    chrome_options = Options()
    chrome_options.add_argument("--ignore-certificate-errors")
    chrome_options.add_argument("--ignore-ssl-errors")
    chrome_options.add_argument("--headless")  # optional
    chrome_options.add_argument("--disable-gpu")
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")
    driver = webdriver.Chrome(options=chrome_options)
    return driver

def scrape_page(driver, url):
    driver.get(url)
    time.sleep(2)  # wait for page to load
    content = driver.find_element(By.TAG_NAME, "body").text
    return content

# ----------------------------
# Link extraction
# ----------------------------
def get_internal_links(driver, base_url):
    links = set()
    for a in driver.find_elements(By.TAG_NAME, "a"):
        href = a.get_attribute("href")
        if href and urlparse(href).netloc == urlparse(base_url).netloc:
            links.add(href.split("#")[0])  # remove anchor links
    return links

# ----------------------------
# FAISS Vectorstore
# ----------------------------
def get_embeddings():
    return OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)

def crawl_website(base_url):
    driver = init_browser()
    try:
        to_visit = set([base_url])
        visited = set()
        all_docs = []

        while to_visit:
            url = to_visit.pop()
            if url in visited:
                continue
            print(f"Scraping: {url}")
            try:
                content = scrape_page(driver, url)
                all_docs.append(Document(page_content=content, metadata={"source": url}))
                visited.add(url)
                links = get_internal_links(driver, base_url)
                to_visit.update(links - visited)
            except Exception as e:
                print(f"Failed to scrape {url}: {e}")
        return all_docs
    finally:
        driver.quit()

def build_vectorstore_from_website(base_url):
    docs = crawl_website(base_url)
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local("faiss_index_full")
    print("Full website vectorstore built and saved.")
    return vectorstore

def load_vectorstore(base_url):
    if os.path.exists("faiss_index_full"):
        embeddings = get_embeddings()
        vectorstore = FAISS.load_local("faiss_index_full", embeddings)
        print("Vectorstore loaded from local index.")
        return vectorstore
    else:
        return build_vectorstore_from_website(base_url)

# ----------------------------
# Example usage
# ----------------------------
if __name__ == "__main__":
    homepage = "https://hubcom.co/"
    vs = load_vectorstore(homepage)
