import logging
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate

from app.config import settings
from app.rag.retriever import get_retriever

logger = logging.getLogger(__name__)

# Prompt defined precisely per instructions
PROMPT_TEMPLATE = """You are an AI assistant.

Use the following context to answer the question.

Context:
{context}

Question:
{question}

Rules:
1. Only use the context.
2. If the answer is not present, say you don't know.
3. Do not make up information.
"""

def get_rag_chain() -> RetrievalQA:
    """
    Constructs and returns the RetrievalQA chain.
    """
    logger.info("Initializing RetrievalQA chain...")
    
    if not settings.groq_api_key:
        logger.warning("GROQ_API_KEY is not set. Retrieval chain initialization will proceed but calls will fail.")
        # We don't crash here so that the app starts up successfully even if credentials are not ready
        
    try:
        # Load LLM
        llm = ChatGroq(
            groq_api_key=settings.groq_api_key,
            model_name="llama-3.3-70b-versatile",
            temperature=0
        )
        
        # Define the QA Prompt
        prompt = PromptTemplate(
            template=PROMPT_TEMPLATE,
            input_variables=["context", "question"]
        )
        
        # Get Retriever
        retriever = get_retriever()
        
        # Build Chain
        # return_source_documents is useful for debugging RAG systems to see what was retrieved
        chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": prompt}
        )
        logger.info("RetrievalQA chain initialized successfully.")
        return chain
    except Exception as e:
        logger.error(f"Failed to initialize RetrievalQA chain: {str(e)}")
        raise e
