import os
from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (PyPDFLoader,  TextLoader,Docx2txtLoader)
from langchain.schema import Document

class DocumentProcessor:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.text_splitter = RecursiveCharacterTextSplitter(
             # Each chunk will have up to 500 characters
            chunk_size=chunk_size,
             # Each chunk will overlap 50 characters with the next
            chunk_overlap=chunk_overlap,

            length_function=len,
        )
    

     # This function loads documents from a folder and returns them as a list of Document objects
    def load_documents(self, documents_path: str) -> List[Document]:
        
        documents = []
        
        for filename in os.listdir(documents_path):
            file_path = os.path.join(documents_path, filename)
            
            try:
                if filename.endswith('.pdf'):
                    loader = PyPDFLoader(file_path)
                elif filename.endswith('.txt'):
                    loader = TextLoader(file_path)
                elif filename.endswith('.docx'):
                    loader = Docx2txtLoader(file_path)
                else:
                    print(f"Unsupported file type: {filename}")
                    continue
                
                docs = loader.load()
                for doc in docs:
                    doc.metadata['source'] = filename
                documents.extend(docs)
                print(f"Loaded: {filename}")
                
            except Exception as e:
                print(f"Error loading {filename}: {str(e)}")
        
        return documents
    

    # This function splits all loaded documents into smaller chunks
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        
        return self.text_splitter.split_documents(documents)