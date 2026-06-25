import logging
from langchain_community.embeddings import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)

# Cache the embeddings object to avoid reloading model multiple times
_embeddings = None

def get_embeddings_model():
    """
    Initializes and returns the HuggingFaceEmbeddings model.
    Uses sentence-transformers/all-MiniLM-L6-v2 by default.
    """
    global _embeddings
    if _embeddings is None:
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
        logger.info(f"Initializing HuggingFace embeddings model: {model_name}")
        try:
            # We initialize with cpu device by default for compatibility
            _embeddings = HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': False}
            )
            logger.info("Embeddings model initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize HuggingFace Embeddings: {str(e)}")
            raise e
    return _embeddings
