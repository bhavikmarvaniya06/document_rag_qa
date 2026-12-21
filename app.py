
from flask import Flask, request, jsonify, render_template, session
from dotenv import load_dotenv
from werkzeug.exceptions import HTTPException

import os
import gc
import json
import time
import uuid
import re
import ctypes
import ctypes.wintypes

from collections import OrderedDict
from typing import Dict

load_dotenv()

import pdfplumber

from pipeline.extract_text import extract_text_from_pdf
from pipeline.chunker import chunk_text
from pipeline.embedder import embed_chunks, embed_query
from pipeline.vectordb import VectorDB
from pipeline.generator import generate_answer
from pipeline.question_classifier import is_broad_question
from pipeline.graph import build_rag_graph


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

ALLOWED_EXTENSION = ".pdf"

MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024
MAX_PAGES = 200
MAX_EXTRACTED_TEXT_CHARS = 900_000
MAX_CHUNKS = 2_000

MAX_SESSIONS = 3
SESSION_TTL = 30 * 60

# Keep the last 10 question-answer exchanges.
MAX_HISTORY_TURNS = 10

UPLOAD_FOLDER = "uploads"
FEEDBACK_LOG = "feedback_log.jsonl"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)

app.secret_key = os.environ.get(
    "SECRET_KEY",
    "dev-secret-key-change-in-production"
)

app.config["MAX_CONTENT_LENGTH"] = (
    MAX_FILE_SIZE_BYTES + 100 * 1024
)

session_store: "OrderedDict[str, Dict[str, object]]" = OrderedDict()


def _process_rss_mb():
    if os.name == "nt":
        try:
            class ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.wintypes.DWORD),
                    ("PageFaultCount", ctypes.wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)
                ]

            counters = ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            get_process_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
            get_process_memory_info.argtypes = [
                ctypes.wintypes.HANDLE,
                ctypes.POINTER(ProcessMemoryCounters),
                ctypes.wintypes.DWORD
            ]
            get_process_memory_info.restype = ctypes.wintypes.BOOL
            process_handle = ctypes.windll.kernel32.GetCurrentProcess()

            if get_process_memory_info(
                process_handle,
                ctypes.byref(counters),
                counters.cb
            ):
                return counters.WorkingSetSize / (1024 * 1024)
        except (AttributeError, OSError):
            pass

        return None

    try:
        with open("/proc/self/status", encoding="utf-8") as status_file:
            for line in status_file:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        return None

    return None


def log_memory(stage: str, **details) -> None:
    rss_mb = _process_rss_mb()
    rss_text = f"{rss_mb:.1f} MB" if rss_mb is not None else "unavailable"
    detail_text = " ".join(
        f"{key}={value}" for key, value in details.items()
    )
    detail_suffix = f" | {detail_text}" if detail_text else ""
    print(
        f"[MEMORY] {stage} | RSS={rss_text}{detail_suffix}",
        flush=True
    )


log_memory("application-ready")


# ---------------------------------------------------------
# FOLLOW-UP QUESTION DETECTION
# ---------------------------------------------------------

FOLLOW_UP_PATTERNS = [
    r"^give me more$",
    r"^tell me more$",
    r"^explain more$",
    r"^explain it more$",
    r"^more details$",
    r"^more detail$",
    r"^continue$",
    r"^go on$",
    r"^elaborate$",
    r"^elaborate more$",
    r"^explain further$",
    r"^in detail$",
    r"^with example$",
    r"^give example$",
    r"^give me an example$",
    r"^show example$",
    r"^another example$",
    r"^one more example$",
    r"^what else$",
    r"^anything else$",
    r"^why$",
    r"^how so$",
    r"^how does it work$",
    r"^what about that$",
    r"^what about it$",
]

FOLLOW_UP_STARTS = (
    "explain more",
    "tell me more",
    "give me more",
    "more details",
    "more detail",
    "continue",
    "elaborate",
    "go on",
    "give an example",
    "give me an example",
    "show me an example",
    "another example",
    "what about its",
    "what about their",
    "what are its",
    "what are their",
    "why is it",
    "how does it",
    "how do you",
    "can you explain",
    "can you elaborate",
)

def is_follow_up_question(question: str) -> bool:
    """
    Identify short follow-up questions that depend
    on the previous conversation.
    """

    cleaned = question.lower().strip()
    cleaned = re.sub(r"[.!?]+$", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)

    for pattern in FOLLOW_UP_PATTERNS:
        if re.match(pattern, cleaned):
            return True

    return cleaned.startswith(FOLLOW_UP_STARTS)


def get_previous_topic(history):
    """
    Find the latest meaningful question in history.
    Ignore earlier follow-up questions.
    """

    for old_question, old_answer in reversed(history):

        if not is_follow_up_question(old_question):
            return old_question, old_answer

    if history:
        return history[-1]

    return None, None


def build_contextual_question(question, history):
    """
    Convert a follow-up into a context-aware question.

    Example:
    Previous: What is Python?
    Current: Give me more

    Converted:
    Explain Python in more detail.
    """

    if not history or not is_follow_up_question(question):
        return question

    previous_question, previous_answer = get_previous_topic(history)

    if not previous_question:
        return question

    # Keep context short to avoid unnecessarily large prompts.
    previous_question = str(previous_question)[:300]
    previous_answer = str(previous_answer)[:300]

    return (
        f"Previous topic: {previous_question}\n"
        f"Previous answer: {previous_answer}\n"
        f"Follow-up: {question}"
    )


# ---------------------------------------------------------
# ERROR HANDLERS
# ---------------------------------------------------------

@app.errorhandler(HTTPException)
def handle_http_error(error):

    if error.code == 413:
        message = (
            f"File too large. Please upload a PDF under "
            f"{MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."
        )
    else:
        message = error.description

    return jsonify({"error": message}), error.code


@app.errorhandler(Exception)
def handle_any_error(error):

    app.logger.exception(error)

    return jsonify({
        "error": str(error) or "Unexpected server error."
    }), 500


# ---------------------------------------------------------
# SESSION MANAGEMENT
# ---------------------------------------------------------

def get_session_id() -> str:

    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())

    return session["session_id"]


def get_session_data() -> Dict[str, object]:

    now = time.time()

    expired_sessions = [
        sid
        for sid, data in session_store.items()
        if now - data["last_used"] > SESSION_TTL
    ]

    for sid in expired_sessions:
        session_store.pop(sid, None)

    if expired_sessions:
        print(
            f"[SESSION] Removed {len(expired_sessions)} expired session(s).",
            flush=True
        )

    session_id = get_session_id()

    if session_id not in session_store:

        while len(session_store) >= MAX_SESSIONS:
            session_store.popitem(last=False)

        session_store[session_id] = {
            "vector_db": VectorDB(embedding_dim=384),
            "rag_graph": None,
            "history": [],
            "last_used": now,
            "document_name": None
        }
        log_memory(
            "session-created",
            sessions=len(session_store)
        )

    session_store[session_id]["last_used"] = now
    session_store.move_to_end(session_id)

    return session_store[session_id]


# ---------------------------------------------------------
# HOME
# ---------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


# ---------------------------------------------------------
# HEALTH CHECK
# ---------------------------------------------------------

@app.route("/health")
def health():

    return jsonify({
        "status": "ok",
        "message": "Document QA API is running"
    })


# ---------------------------------------------------------
# PDF UPLOAD
# ---------------------------------------------------------

@app.route("/upload", methods=["POST"])
def upload():

    if "pdf" not in request.files:
        return jsonify({
            "error": "No PDF file provided."
        }), 400

    pdf_file = request.files["pdf"]

    if not pdf_file.filename:
        return jsonify({
            "error": "No file selected."
        }), 400

    if not pdf_file.filename.lower().endswith(ALLOWED_EXTENSION):
        return jsonify({
            "error": "Only PDF files are supported."
        }), 400

    pdf_file.stream.seek(0, os.SEEK_END)
    file_size = pdf_file.stream.tell()
    pdf_file.stream.seek(0)

    if file_size == 0:
        return jsonify({
            "error": "Uploaded file is empty."
        }), 400

    if file_size > MAX_FILE_SIZE_BYTES:
        return jsonify({
            "error": "PDF exceeds the 20 MB limit."
        }), 413

    save_path = os.path.join(
        UPLOAD_FOLDER,
        f"{uuid.uuid4().hex}.pdf"
    )

    pdf_file.save(save_path)

    upload_start = time.perf_counter()
    extracted_pages = None
    chunks = None
    embedded_chunks = None
    log_memory(
        "upload-start",
        file_mb=round(file_size / (1024 * 1024), 2)
    )

    try:

        try:
            with pdfplumber.open(save_path) as pdf:
                page_count = len(pdf.pages)

        except MemoryError:
            raise
        except Exception:
            return jsonify({
                "error": "Invalid or corrupted PDF."
            }), 400

        if page_count == 0:
            return jsonify({
                "error": "PDF has no pages."
            }), 400

        if page_count > MAX_PAGES:
            return jsonify({
                "error": (
                    f"PDF has {page_count} pages. "
                    f"Maximum allowed is {MAX_PAGES}."
                )
            }), 413

        try:
            extracted_pages = extract_text_from_pdf(
                save_path,
                max_chars=MAX_EXTRACTED_TEXT_CHARS
            )
        except ValueError as error:
            return jsonify({"error": str(error)}), 413

        if not extracted_pages:
            return jsonify({
                "error": (
                    "No readable text found. "
                    "The PDF may be scanned and require OCR."
                )
            }), 422

        extracted_characters = sum(
            len(page["text"]) for page in extracted_pages
        )
        log_memory(
            "text-extracted",
            pages=page_count,
            characters=extracted_characters
        )

        chunks = chunk_text(extracted_pages)
        del extracted_pages
        extracted_pages = None
        gc.collect()

        if not chunks:
            return jsonify({
                "error": "Could not create text chunks from PDF."
            }), 422

        if len(chunks) > MAX_CHUNKS:
            return jsonify({
                "error": (
                    f"PDF creates {len(chunks)} text chunks. "
                    f"The safe processing limit is {MAX_CHUNKS} chunks; "
                    "please upload a shorter or less text-dense PDF."
                )
            }), 413

        log_memory("chunks-created", chunks=len(chunks))
        log_memory("embedding-start", chunks=len(chunks))
        embedded_chunks = embed_chunks(chunks)
        log_memory("embedding-complete", chunks=len(embedded_chunks))

        session_data = get_session_data()

        log_memory("indexing-start", chunks=len(embedded_chunks))
        new_vector_db = VectorDB(embedding_dim=384)

        new_vector_db.add_chunks(embedded_chunks)

        session_data["rag_graph"] = None
        session_data["vector_db"] = new_vector_db
        session_data["rag_graph"] = build_rag_graph(new_vector_db)
        gc.collect()
        log_memory(
            "indexing-complete",
            chunks=new_vector_db.index.ntotal
        )

        # Clear old conversation when a new PDF is uploaded.
        session_data["history"] = []

        session_data["document_name"] = pdf_file.filename

        elapsed = time.perf_counter() - upload_start

        print(
            f"[PERFORMANCE] PDF upload/indexing: "
            f"{elapsed:.2f}s | Pages: {page_count} | "
            f"Chunks: {len(embedded_chunks)}"
        )

        return jsonify({
            "message": "PDF processed successfully.",
            "pages": page_count,
            "chunks_indexed": len(embedded_chunks)
        })

    except MemoryError:
        app.logger.exception("Insufficient memory while processing PDF.")
        return jsonify({
            "error": (
                "The PDF could not be processed within available memory. "
                "Please try a shorter or less text-dense PDF."
            )
        }), 413

    except (FileNotFoundError, RuntimeError) as error:

        app.logger.exception(error)

        return jsonify({
            "error": str(error)
        }), 500

    finally:

        if os.path.exists(save_path):
            os.remove(save_path)

        del extracted_pages, chunks, embedded_chunks
        gc.collect()
        log_memory("upload-cleanup")


# ---------------------------------------------------------
# ASK QUESTION WITH CONVERSATION MEMORY
# ---------------------------------------------------------

@app.route("/ask", methods=["POST"])
def ask():

    request_start = time.perf_counter()

    data = request.get_json(silent=True) or {}

    question = str(
        data.get("question", "")
    ).strip()

    if not question:
        return jsonify({
            "error": "Please enter a question."
        }), 400

    session_data = get_session_data()

    vector_db = session_data["vector_db"]
    history = session_data["history"]

    if not vector_db.get_all_chunks():
        return jsonify({
            "error": "No document uploaded yet for this session."
        }), 400

    log_memory(
        "question-start",
        chunks=vector_db.index.ntotal,
        history_turns=len(history)
    )

    try:

        # Detect and resolve follow-up questions.
        contextual_question = build_contextual_question(
            question,
            history
        )

        if contextual_question != question:
            print(
                "[CONVERSATION] Follow-up detected. "
                "Previous topic connected."
            )

        # Build RAG graph.
        rag_graph = session_data.get("rag_graph")

        if rag_graph is None:
            rag_graph = build_rag_graph(vector_db)
            session_data["rag_graph"] = rag_graph

        result = rag_graph.invoke({

            # Keep the user's original question for answer generation.
            "question": question,

            # Use conversation context only to improve retrieval.
            "current_query": contextual_question,

            # Keep original conversation history.
            "history": history[-MAX_HISTORY_TURNS:],

            "is_broad": None,
            "context_chunks": None,
            "answer": None,
            "provider": None,
            "retrieval_attempts": 0
        })

        answer = result["answer"]

        # Store original user question and generated answer.
        # Do not store the internal rewritten prompt.
        history.append((
            question,
            answer
        ))

        # Keep the latest 10 exchanges.
        session_data["history"] = history[-MAX_HISTORY_TURNS:]

        total_time = time.perf_counter() - request_start

        print(
            f"[PERFORMANCE] Complete /ask request: "
            f"{total_time:.2f}s | "
            f"Provider: {result.get('provider')} | "
            f"History: {len(session_data['history'])}"
        )
        log_memory(
            "question-complete",
            provider=result.get("provider"),
            response_seconds=round(total_time, 2)
        )

        return jsonify({
            "answer": answer,
            "provider": result["provider"],
            "response_time_seconds": round(total_time, 2)
        })

    except Exception as error:

        app.logger.exception(error)
        log_memory("question-failed", error_type=type(error).__name__)

        return jsonify({
            "error": (
                f"Failed to generate answer: {str(error)}"
            )
        }), 503


# ---------------------------------------------------------
# FEEDBACK
# ---------------------------------------------------------

@app.route("/feedback", methods=["POST"])
def feedback():

    data = request.get_json(silent=True) or {}

    if not data.get("question") or not data.get("rating"):
        return jsonify({
            "error": "Missing question or rating."
        }), 400

    question = str(data["question"]).strip()
    answer = data.get("answer", "")
    rating = data["rating"]
    comment = data.get("comment", "")

    if rating not in ("up", "down"):
        return jsonify({
            "error": "Rating must be up or down."
        }), 400

    with open(
        FEEDBACK_LOG,
        "a",
        encoding="utf-8"
    ) as log_file:

        log_file.write(
            json.dumps({
                "session_id": get_session_id(),
                "question": question,
                "answer": answer,
                "rating": rating,
                "comment": comment,
                "timestamp": time.time()
            }, ensure_ascii=False) + "\n"
        )

    if rating != "down":
        return jsonify({
            "logged": True
        })

    session_data = get_session_data()

    vector_db = session_data["vector_db"]
    history = session_data["history"]

    if not vector_db.get_all_chunks():
        return jsonify({
            "logged": True,
            "regenerated": False
        })

    try:

        if is_broad_question(question):
            context_chunks = vector_db.get_all_chunks()

        else:
            query_embedding = embed_query(question)

            context_chunks = vector_db.search(
                query_embedding,
                top_k=3
            )

        history_for_retry = history

        if history and history[-1][0] == question:
            history_for_retry = history[:-1]

        new_answer, provider = generate_answer(
            context_chunks,
            question,
            history_for_retry
        )

        if history and history[-1][0] == question:
            history[-1] = (
                question,
                new_answer
            )

            session_data["history"] = history[-MAX_HISTORY_TURNS:]

        return jsonify({
            "logged": True,
            "regenerated": True,
            "answer": new_answer,
            "provider": provider
        })

    except Exception as error:

        app.logger.exception(error)

        return jsonify({
            "logged": True,
            "regenerated": False,
            "error": str(error)
        }), 503


# ---------------------------------------------------------
# RUN SERVER
# ---------------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True
    )
