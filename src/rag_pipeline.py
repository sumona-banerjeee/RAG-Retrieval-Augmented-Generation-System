from typing import Dict, List, Tuple
from langchain.schema import Document
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

class RAGPipeline:
    def __init__(self, model_name: str = "google/flan-t5-large"):
        print(f"Loading model: {model_name}")
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load tokenizer for turning text into tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Load the actual language model and move it to the selected device
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)

#It create a prompt to instruct the model how to answer.
    def _create_prompt(self, query: str, context: str) -> str:
        
        return f"""Answer the question using the context below. Be concise and accurate.

Context: {context}

Question: {query}

Answer:"""

    def generate_answer(self, query: str, context: str) -> str:

        # It will build the full prompt using context and question.
        prompt = self._create_prompt(query, context)

        try:
             # It will convert the prompt into token IDs that is numerical input for the model
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=1024
            ).to(self.device)

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.7, # Controls creativity as the lower Controls creativity = more deterministic
                do_sample=False
            )

            # Decode the token back into text which will understand by the human.
            answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

            #if it is empty, it will return this message
            return answer if answer else "I couldn't generate a proper answer based on the context."

        except Exception as e:
            return f"Error generating answer: {str(e)}"

    def process_query(self, query: str, docs_with_scores: List[Tuple[Document, float]]) -> Dict:
        
        from .retriever import Retriever

        retriever = Retriever(None)  # We pass docs directly
        context = retriever.format_context(docs_with_scores)
        answer = self.generate_answer(query, context)

#Making a list to store where the answer information came from
        citations = []
        for doc, score in docs_with_scores:
            citations.append({
                'source': doc.metadata.get('source', 'Unknown'),
                'content': doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                'relevance_score': float(score)
            })

        return {
            'query': query,
            'answer': answer,
            'citations': citations,
            'context': context
        }
