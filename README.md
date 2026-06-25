# PDF QA RAG System

A production-ready PDF Question Answering System built using Retrieval-Augmented Generation (RAG) architecture.

## Tech Stack
- **Backend**: Python + FastAPI
- **LLM**: Groq API (`llama-3.3-70b-versatile` via LangChain Groq)
- **Vector Database**: Qdrant (Docker)
- **Embeddings**: HuggingFace embeddings (`sentence-transformers/all-MiniLM-L6-v2`)
- **PDF Processing**: PyPDFLoader (LangChain)
- **Framework**: LangChain

---

## Project Structure

```text
pdf_rag_system/
│
├── app/
│   ├── main.py
│   ├── config.py
│   ├── rag/
│   │   ├── loader.py
│   │   ├── embeddings.py
│   │   ├── vectorstore.py
│   │   ├── retriever.py
│   │   └── chain.py
│   │
│   └── api/
│       └── routes.py
│
├── uploads/
├── .env
├── requirements.txt
├── docker-compose.yml
└── README.md
```

---

## Setup Instructions

### 1. Prerequisites
- Python 3.9+
- Docker & Docker Compose
- Groq API Key (get it from [console.groq.com](https://console.groq.com/))

### 2. Clone/Move to Project Directory
Ensure you are in the project folder:
```bash
cd pdf_rag_system
```

### 3. Environment Variables
Configure your `.env` file at the root:
```env
GROQ_API_KEY=your_actual_groq_api_key
QDRANT_URL=http://localhost:6333
```

### 4. Run Vector Database (Qdrant)
Start Qdrant container in the background:
```bash
docker compose up -d
```
Verify Qdrant is running by visiting the Web Dashboard at: [http://localhost:6333/dashboard](http://localhost:6333/dashboard)

### 5. Install Dependencies
Create a virtual environment and install the required Python packages:
```bash
python -m venv venv
venv\Scripts\activate   # On Windows
# source venv/bin/activate # On Unix/macOS

pip install -r requirements.txt
```

### 6. Run FastAPI Backend
Start the development server:
```bash
uvicorn app.main:app --reload
```

---

## API Documentation

Once the backend is running, open your browser and navigate to:
👉 **[http://localhost:8000/docs](http://localhost:8000/docs)** (Swagger UI)

### 1. Upload PDF Endpoint
* **Route**: `POST /upload`
* **Content-Type**: `multipart/form-data`
* **Input**: PDF file
* **Process**:
  1. Saves the PDF file to `uploads/`.
  2. Extracts text pages using `PyPDFLoader`.
  3. Splits text into chunks of `1000` characters with `200` overlap.
  4. Generates local embeddings via HuggingFace `all-MiniLM-L6-v2`.
  5. Stores vectors in Qdrant DB.

### 2. Ask Question Endpoint
* **Route**: `POST /ask`
* **Content-Type**: `application/json`
* **Body**:
  ```json
  {
    "question": "your question here"
  }
  ```
* **Process**:
  1. Searches Qdrant for top-4 similar text chunks.
  2. Constructs a RAG prompt with retrieved context.
  3. Queries Groq API (`llama-3.3-70b-versatile`, temperature `0`).
  4. Returns final answer and reference document sources.
