import logging
from langchain_core.vectorstores import VectorStoreRetriever
from app.rag.vectorstore import get_vector_store
from app.rag.embeddings import get_embeddings_model

logger = logging.getLogger(__name__)

def get_retriever(k: int = 4) -> VectorStoreRetriever:
    """
    Returns a retriever constructed from the Qdrant vector store.
    """
    logger.info(f"Initializing retriever with k={k}")
    try:
        embeddings = get_embeddings_model()
        vector_store = get_vector_store(embeddings)
        return vector_store.as_retriever(search_kwargs={"k": k})
    except Exception as e:
        logger.error(f"Failed to get retriever: {str(e)}")
        raise e
