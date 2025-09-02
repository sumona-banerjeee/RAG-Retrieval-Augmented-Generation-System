#!/usr/bin/env python3

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.document_processor import DocumentProcessor
from src.vector_store import VectorStore
from config.settings import *

def main():
    print("Starting document ingestion...")
    
    # Initialize components
    processor = DocumentProcessor(CHUNK_SIZE, CHUNK_OVERLAP)
    vector_store = VectorStore(EMBEDDING_MODEL, VECTOR_DB_PATH)
    
    # Load and process documents
    documents = processor.load_documents("data/documents")
    if not documents:
        print("No documents found in data/documents/")
        return
    
    print(f"Loaded {len(documents)} documents")
    
    # Chunk documents
    chunks = processor.chunk_documents(documents)
    print(f"Created {len(chunks)} chunks")
    
    # Create vector store
    vector_store.create_vectorstore(chunks)
    print("Document ingestion complete!")

if __name__ == "__main__":
    main()