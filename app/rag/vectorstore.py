import logging
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import Distance, VectorParams
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document
from typing import List

from app.config import settings

logger = logging.getLogger(__name__)

# Cache Qdrant client
_client = None

def get_qdrant_client() -> QdrantClient:
    """
    Returns a QdrantClient connected to the configured Qdrant URL.
    """
    global _client
    if _client is None:
        logger.info(f"Connecting to Qdrant at: {settings.qdrant_url}")
        try:
            _client = QdrantClient(url=settings.qdrant_url)
            # Ping database to verify connection
            _client.get_collections()
            logger.info("Connected to Qdrant successfully.")
        except Exception as e:
            logger.error(f"Failed to connect to Qdrant: {str(e)}")
            raise e
    return _client

def init_collection(client: QdrantClient, collection_name: str, vector_size: int = 384):
    """
    Ensures that a collection exists in Qdrant with the correct vector size and distance metric.
    """
    try:
        exists = client.collection_exists(collection_name)
        if not exists:
            logger.info(f"Collection '{collection_name}' does not exist. Creating it.")
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
            logger.info(f"Collection '{collection_name}' created successfully.")
        else:
            logger.info(f"Collection '{collection_name}' already exists.")
    except Exception as e:
        logger.error(f"Error checking/creating Qdrant collection: {str(e)}")
        raise e

def get_vector_store(embeddings) -> QdrantVectorStore:
    """
    Returns the LangChain QdrantVectorStore instance.
    """
    client = get_qdrant_client()
    # MiniLM-L6-v2 produces vectors of size 384
    init_collection(client, settings.qdrant_collection_name, vector_size=384)
    
    return QdrantVectorStore(
        client=client,
        collection_name=settings.qdrant_collection_name,
        embeddings=embeddings
    )

def add_documents_to_store(documents: List[Document], embeddings) -> None:
    """
    Adds a list of LangChain Documents to the Qdrant vector store.
    """
    logger.info(f"Indexing {len(documents)} document chunks in Qdrant...")
    try:
        vector_store = get_vector_store(embeddings)
        vector_store.add_documents(documents)
        logger.info("Indexing completed successfully.")
    except Exception as e:
        logger.error(f"Failed to add documents to Qdrant: {str(e)}")
        raise e
