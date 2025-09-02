import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.vector_store import VectorStore
from src.retriever import Retriever
from src.rag_pipeline import RAGPipeline
from config.settings import *

def main():
    print("RAG System")
    print("*" * 50)

    # Initialize components
    vector_store = VectorStore(EMBEDDING_MODEL, VECTOR_DB_PATH)

    # Load vector store
    if not vector_store.load_vectorstore():
        print("No vector store found! Please run 'python ingest_documents.py' first.")
        return

    retriever = Retriever(vector_store, TOP_K_RETRIEVAL)
    rag_pipeline = RAGPipeline()

    print("System ready! Type 'q' to exit.")
    print("*" * 50)
    print(" " * 50)

    while True:
        query = input("Enter your question: ").strip()

        if query.lower() in ['q', 'quit', 'exit']:
            break

        if not query:
            continue

        try:
            # Retrieve relevant documents
            docs_with_scores = retriever.retrieve_documents(query)

            # Generate answer
            result = rag_pipeline.process_query(query, docs_with_scores)

            # Display results
            print(f"\nAnswer:\n{result['answer']}\n")

            if result['citations']:
                print("Citations:")
                for i, citation in enumerate(result['citations'], 1):
                    print(f"  [{i}] {citation['source']} (Score: {citation['relevance_score']:.3f})")
                    print(f"      Preview: {citation['content'][:150]}...")
            else:
                print("No citations found.")

        except Exception as e:
            print(f"Error: {str(e)}")

if __name__ == "__main__":
    main()
