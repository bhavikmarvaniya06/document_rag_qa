
# Document Q&A — RAG-Based PDF Assistant

An AI-powered PDF Question Answering system built using Retrieval-Augmented Generation (RAG). Upload a PDF and ask questions in plain language. The system retrieves relevant document chunks and generates context-aware answers using Gemini AI and Groq.

**Author:** Bhavik Marvaniya

**GitHub Repository:** https://github.com/bhavikmarvaniya06/document-qa-rag

**Live Demo:** https://document-rag-qa.onrender.com

---

## Features

- Upload PDF documents and extract text.
- Intelligent document chunking with page tracking.
- Semantic search using Sentence Transformers.
- FAISS vector database for similarity search.
- Context-aware answers using RAG.
- Conversation history and follow-up question support.
- Gemini AI as the primary LLM provider.
- Groq as a fallback provider.
- LangGraph-based RAG workflow.
- Relevance checking and retrieval retry mechanism.
- Markdown rendering for AI-generated answers.
- User feedback with thumbs-up and thumbs-down.

---

## Technology Stack

| Component | Technology |
|---|---|
| Backend | Python, Flask |
| Frontend | HTML, CSS, JavaScript |
| AI / LLM | Gemini API, Groq API |
| RAG Framework | LangGraph |
| Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| PDF Extraction | pdfplumber |
| Deployment | Docker, Render |

---

## Project Architecture

```text
PDF Upload
    |
    v
Text Extraction (pdfplumber)
    |
    v
Text Chunking
    |
    v
Sentence Transformers
    |
    v
FAISS Vector Database
    |
    v
User Question
    |
    v
Question Classification
    |
    v
Relevant Document Retrieval
    |
    v
Relevance Checking
    |
    v
Gemini AI / Groq Fallback
    |
    v
Context-Aware Answer
```

---

## Project Structure

```text
document-qa-rag/
│
├── pipeline/
│   ├── __init__.py
│   ├── extract_text.py
│   ├── chunker.py
│   ├── embedder.py
│   ├── vectordb.py
│   ├── question_classifier.py
│   ├── generator.py
│   ├── relevance.py
│   └── graph.py
│
├── templates/
│   └── index.html
│
├── uploads/
│
├── app.py
├── requirements.txt
├── Dockerfile
├── .gitignore
└── README.md
```

---

## Performance Optimizations

The latest optimization pass reduces repeated work and limits unnecessary processing.

- Cache up to 64 query embeddings.
- Reuse the compiled RAG graph for each uploaded document.
- Retrieve up to 3 chunks for focused questions and 10 for broad questions.
- Include recent conversation context when a question appears to be a follow-up.
- Limit unnecessary conversation history in prompts.
- Try Gemini once and use Groq as a fallback when the primary request fails.
- Bound provider calls to 30 seconds and log Gemini fallback tracebacks server-side.
- Reuse one embedding model, embed and index in small batches, and run one Gunicorn worker.
- Use lightweight hash embeddings on Render to avoid embedding-model memory restarts.
- Limit PDFs to 200 pages, 900,000 extracted characters, and 2,000 chunks for bounded processing.
- Preserve existing PDF upload and question-answering functionality.

Note: End-to-end response-time improvement has not been measured.

---

## Installation and Setup

### 1. Clone Repository

```bash
git clone https://github.com/bhavikmarvaniya06/document-qa-rag.git
cd document-qa-rag
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

Activate on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
SECRET_KEY=your_secret_key
```

Never upload your `.env` file to GitHub.

### 5. Run Application

```bash
python app.py
```

Open in browser:

```text
http://127.0.0.1:5000
```

---

## Deployment

The application is deployed using Docker on Render.

**Live Application:** https://document-rag-qa.onrender.com

---

## Known Limitations

- Session data is stored in server memory.
- Session data is cleared after server restart or redeployment.
- Render Free services may sleep after inactivity.
- Large PDF uploads can increase memory usage.
- Gemini and Groq API usage depends on their respective rate limits.
- Retrieval relevance checking is implemented, but genuine query reformulation remains a future improvement.

---

## Author

**Bhavik Marvaniya**

- GitHub: https://github.com/bhavikmarvaniya06
- Project Repository: https://github.com/bhavikmarvaniya06/document-qa-rag
- Live Demo: https://document-rag-qa.onrender.com

---

**Developed by Bhavik Marvaniya**
