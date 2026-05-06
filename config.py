
MODEL_EMBEDDING_NAME = "paraphrase-multilingual-mpnet-base-v2"
MODEL_LLM_NAME = "llama-3.3-70b-versatile"

# PATHS

FAISS_INDEX_PATH = "faiss_index/index.faiss"
CHUNKS_PATH = "faiss_index/chunks.json"
DATA_PATH = "data/tmdb_5000_movies.csv"
CONTEXT_PATH = "context.txt"

# RAG PARAMETERS
TOP_K = 5
SEUIL_PERTINENCE = 6.0

# Chunking
CHUNK_TAILLE_MAX = 500
CHUNK_OVERLAP = 50

# Embedding batch size
BATCH_SIZE = 64