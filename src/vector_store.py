import os
from typing import List
from langchain.schema import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


class VectorStore:
    def __init__(self, embedding_model: str, db_path: str):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={'device': 'cpu'}
        )
        self.db_path = db_path
        self.vectorstore = None
    
    def create_vectorstore(self, documents: List[Document]):
        """Create a new vector store from documents."""
        print(f"Creating embeddings for {len(documents)} document chunks...")
        
        self.vectorstore = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings
        )
        
        # Save the vector store
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.vectorstore.save_local(self.db_path)
        print(f"Vector store saved to {self.db_path}")
    
    def load_vectorstore(self):
        """Load existing vector store."""
        if os.path.exists(self.db_path):
            self.vectorstore = FAISS.load_local(
                self.db_path,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            print("Vector store loaded successfully!")
            return True
        return False
    
    def add_documents(self, documents: List[Document]):
        """Add new documents to existing vector store."""
        if self.vectorstore is None:
            self.create_vectorstore(documents)
        else:
            self.vectorstore.add_documents(documents)
            self.vectorstore.save_local(self.db_path)