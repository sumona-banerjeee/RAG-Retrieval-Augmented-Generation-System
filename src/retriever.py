from typing import List, Tuple
from langchain.schema import Document


# This class helps get the most relevant documents from the vector store
class Retriever:
    def __init__(self, vectorstore, top_k: int = 3):
        self.vectorstore = vectorstore
        self.top_k = top_k
    
    def retrieve_documents(self, query: str) -> List[Tuple[Document, float]]:
        
        if self.vectorstore.vectorstore is None:
            raise ValueError("Vector store not initialized!")
        
        # Get documents with similarity scores
        docs_with_scores = self.vectorstore.vectorstore.similarity_search_with_score(
            query, k=self.top_k
        )
        
        return docs_with_scores
    
    def format_context(self, docs_with_scores: List[Tuple[Document, float]]) -> str:
        
        context_parts = []
        
        for i, (doc, score) in enumerate(docs_with_scores, 1):
            source = doc.metadata.get('source', 'Unknown')
            context_parts.append(
                f"[Source {i}: {source}]\n{doc.page_content}\n"
            )
        
        return "\n".join(context_parts)