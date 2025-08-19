"""
TODO: Implement web content extraction using LangChain WebBaseLoader

Requirements:
1. Use WebBaseLoader to extract content from web pages
2. Clean and preprocess the extracted text
3. Implement text chunking with overlap
4. Save processed chunks with metadata
5. Handle edge cases (empty content, large documents)

Example usage:
    python extract_content.py --url https://example.com
"""
import json
import os
import argparse
from dotenv import load_dotenv
from bs4 import BeautifulSoup
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


def extract_content_from_url(url: str) -> list[Document]:
    """
    TODO: Implement content extraction from URL

    Args:
        url (str): Website URL to extract content from

    Returns:
        list: List of processed text chunks with metadata
    """
    results: list[Document] = []
    try:
        docs = WebBaseLoader(url).load()
        for eachdoc in docs:
            eachdoc.page_content = clean_html_content(eachdoc.page_content)
            chunks = chunk_text(eachdoc.page_content, 300, 50)
            results.extend(split_each_chunk_with_metadata_doc(chunks, eachdoc))
    except Exception as e:
        print(f"Error: {e} while loading content from specified url: {url}")
    else:
        print(f"successfully loaded content from url: {url}")

    return results


def split_each_chunk_with_metadata_doc(chunk: list, document: Document):
    return map(lambda c: Document(page_content=c, metadata=document.metadata), chunk)


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200):
    """
    TODO: Implement text chunking with overlap

    Args:
        text (str): Text to chunk
        chunk_size (int): Size of each chunk
        overlap (int): Overlap between chunks

    Returns:
        list: List of text chunks
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)

    return splitter.split_text(text)


def save_chunks(chunks: list, output_dir: str = "data/extracted_content"):
    """
    TODO: Save processed chunks to files

    Args:
        chunks (list): List of text chunks
        output_dir (str): Directory to save chunks
    """
    file_name = 'search_data_chunks.json'
    try:
        os.makedirs(output_dir, exist_ok=True)
        file_path = os.path.join(output_dir, file_name)
        serializable_docs = [doc.model_dump() for doc in chunks]
        with open(file_path, 'w', encoding='utf-8') as file:
            json.dump(serializable_docs, file, indent=4, ensure_ascii=False)
        print(f"Text successfully added to '{file_name}' in '{output_dir}'.")

    except OSError as e:
        print(f"Error: {e}")


def clean_html_content(raw_html: str) -> str:
    soup = BeautifulSoup(raw_html, "html.parser")

    # Remove script and style elements
    for tag in soup(["script", "style", "header", "footer", "nav", "aside"]):
        tag.decompose()

    # Get visible text
    text = soup.get_text(separator="\n")

    # Collapse extra whitespace
    cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())

    return cleaned


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract content from web pages")
    parser.add_argument("--url", required=True, help="URL to extract content from")
    parser.add_argument("--output", default="data/extracted_content", help="Output directory")

    args = parser.parse_args()
    web_results = extract_content_from_url(args.url)
    save_chunks(web_results)

    # TODO: Implement main execution logic
    print(f"TODO: Extract content from {args.url}")
