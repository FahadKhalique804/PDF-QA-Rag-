import os
import shutil
import logging
from fastapi import APIRouter, UploadFile, File, HTTPException, status
from pydantic import BaseModel, Field
from typing import List, Dict, Any

from app.config import settings
from app.rag.loader import load_and_split_pdf
from app.rag.embeddings import get_embeddings_model
from app.rag.vectorstore import add_documents_to_store
from app.rag.chain import get_rag_chain

logger = logging.getLogger(__name__)

router = APIRouter()

class AskRequest(BaseModel):
    question: str = Field(..., description="The question you want to ask based on the uploaded PDFs.")

class AskResponse(BaseModel):
    answer: str
    source_documents: List[Dict[str, Any]]

@router.post(
    "/upload",
    status_code=status.HTTP_201_CREATED,
    summary="Upload a PDF file, split into chunks, and index in Qdrant."
)
async def upload_pdf(file: UploadFile = File(...)):
    # Validate file extension
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file format. Only PDF files are supported."
        )
    
    # Ensure uploads directory exists
    os.makedirs(settings.uploads_dir, exist_ok=True)
    
    # Save the file to disk
    file_path = os.path.join(settings.uploads_dir, file.filename)
    try:
        logger.info(f"Saving uploaded file to {file_path}")
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        logger.error(f"Failed to save file: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save file: {str(e)}"
        )
    
    # Process and index the PDF
    try:
        # Load and split
        chunks = load_and_split_pdf(file_path)
        if not chunks:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="PDF could not be split into chunks. Make sure it contains text."
            )
        
        # Load Embeddings model
        embeddings = get_embeddings_model()
        
        # Store in Qdrant
        add_documents_to_store(chunks, embeddings)
        
        return {
            "status": "success",
            "message": f"Successfully processed and indexed '{file.filename}'.",
            "chunks_count": len(chunks)
        }
    except Exception as e:
        # Clean up file in case of failure (optional but good practice)
        if os.path.exists(file_path):
            os.remove(file_path)
        logger.error(f"Error during PDF processing/indexing: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while indexing the document: {str(e)}"
        )

@router.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask a question based on indexed PDF documents."
)
async def ask_question(request: AskRequest):
    # Verify API key is configured
    if not settings.groq_api_key or "your_groq_api_key" in settings.groq_api_key:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="GROQ_API_KEY is not configured in the backend. Please add it to your .env file."
        )
        
    try:
        logger.info(f"Received question: {request.question}")
        
        # Initialize QA chain
        qa_chain = get_rag_chain()
        
        # Run QA chain
        # For RetrievalQA in LangChain, we query using invoke or __call__
        # result = qa_chain({"query": request.question}) # Legacy syntax
        # Using newer invoke syntax:
        response = qa_chain.invoke({"query": request.question})
        
        # Map response structure
        answer = response.get("result", "")
        source_docs = response.get("source_documents", [])
        
        formatted_sources = []
        for doc in source_docs:
            formatted_sources.append({
                "page_content": doc.page_content,
                "metadata": doc.metadata
            })
            
        return AskResponse(
            answer=answer,
            source_documents=formatted_sources
        )
    except Exception as e:
        logger.error(f"Error executing QA query: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while querying the LLM: {str(e)}"
        )
