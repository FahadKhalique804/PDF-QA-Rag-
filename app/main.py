import os
import logging
from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
from app.api.routes import router as api_router

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("pdf_rag_system")

# Initialize FastAPI App
app = FastAPI(
    title="PDF QA RAG System",
    description="A production-ready RAG system to QA PDF documents using FastAPI, LangChain, Qdrant, and Groq.",
    version="1.0.0",
)

# CORS Middleware (useful if frontend is connected)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lifespan / Startup events
@app.on_event("startup")
def on_startup():
    logger.info("Starting up PDF QA RAG System...")
    # Ensure uploads directory exists
    os.makedirs(settings.uploads_dir, exist_ok=True)
    logger.info(f"Uploads directory verified at: {os.path.abspath(settings.uploads_dir)}")

# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception occurred: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred. Please contact the administrator."}
    )

# Root route redirects to Swagger Docs
@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")

# Include Router
app.include_router(api_router, tags=["RAG System"])

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
