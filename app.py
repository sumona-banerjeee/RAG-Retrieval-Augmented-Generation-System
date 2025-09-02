import streamlit as st
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.vector_store import VectorStore
from src.retriever import Retriever
from src.rag_pipeline import RAGPipeline
from config.settings import *

# Page config
st.set_page_config(
    page_title="RAG System",
    page_icon=" AgentAI: ",
    layout="wide"
)

# Initialize session state
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = None

def load_rag_system():
    """Load the RAG system components."""
    try:
        vector_store = VectorStore(EMBEDDING_MODEL, VECTOR_DB_PATH)
        if not vector_store.load_vectorstore():
            return None, "No vector store found. Please ingest documents first."
        
        retriever = Retriever(vector_store, TOP_K_RETRIEVAL)
        rag_pipeline = RAGPipeline()
        
        return (vector_store, retriever, rag_pipeline), "System loaded successfully!"
    except Exception as e:
        return None, f"Error loading system: {str(e)}"

def main():
    st.title(" RAG System - Query Interface")
    
    # Sidebar
    st.sidebar.title("System Status")
    
    if st.sidebar.button("Load/Reload System"):
        with st.spinner("Loading RAG system..."):
            st.session_state.rag_system, message = load_rag_system()
            st.sidebar.write(message)
    
    # Main interface
    if st.session_state.rag_system is None:
        st.warning("Please load the system first using the sidebar.")
        st.info("Make sure you have ingested documents by running: `python ingest_documents.py`")
        return
    
    vector_store, retriever, rag_pipeline = st.session_state.rag_system
    
    # Query interface
    query = st.text_input("Enter your question:", placeholder="What would you like to know?")
    
    if st.button("Search") and query:
        with st.spinner("Generating answer..."):
            try:
                # Retrieve and generate
                docs_with_scores = retriever.retrieve_documents(query)
                result = rag_pipeline.process_query(query, docs_with_scores)
                
                # Display answer
                st.subheader("Answer")
                st.write(result['answer'])
                
                # Display citations
                st.subheader("Sources")
                for i, citation in enumerate(result['citations'], 1):
                    with st.expander(f"Source {i}: {citation['source']} (Relevance: {citation['relevance_score']:.3f})"):
                        st.text(citation['content'])
                        
            except Exception as e:
                st.error(f"Error: {str(e)}")

if __name__ == "__main__":
    main()