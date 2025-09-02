import os
#helps to import function from the .env file.
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Path where the vector database (FAISS) will be saved or loaded from
VECTOR_DB_PATH = "data/vector_db"
# Each document will be split into smaller parts (chunks) of 500 characters
CHUNK_SIZE = 500
# 50 characters from the previous chunk will be repeated in the next chunk (for better context)
CHUNK_OVERLAP = 50

# The embedding model converts text into numbers so we can search it efficiently
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# This is the model that will generate answers from the text
HF_MODEL = "google/flan-t5-large"     

# Number of most relevant document chunks to retrieve for answering the question
TOP_K_RETRIEVAL = 3