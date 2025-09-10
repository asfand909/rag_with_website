from langchain.text_splitter import RecursiveCharacterTextSplitter

def chunk_text(pages: list[dict], chunk_size=1000, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = []
    for page in pages:
        docs = splitter.split_text(page["content"])
        for i, doc in enumerate(docs):
            chunks.append({
                "id": f"{page['url']}_{i}",
                "url": page["url"],
                "content": doc
            })
    return chunks
