# ============================
# app.py — FLASK BACKEND WITH RAG + MULTI UPLOAD + BLOCKCHAIN + PRETTY SUMMARY
# ============================

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv
import os
import uuid
import sqlite3
import hashlib
import time

from document_processor import extract_from_pdf, ocr_images
from image_processor import process_image, vision_analyze
from llm_client import (
    summarize_document,
    answer_question_with_context,
    compare_documents,
    LLMError,
    _chat as llmchat,  # used for pretty formatting + analysis prompt
)

# --- RAG / PINECONE / EMBEDDINGS ---
from pinecone import Pinecone
import google.generativeai as genai

# --- Local "blockchain" audit (Merkle-based) ---
from blockchain import record_audit, anchor_latest_merkle_root

load_dotenv()

app = Flask(__name__, static_folder="static", static_url_path="/static")
CORS(app)

DB_PATH = "db.sqlite3"

# =========================================
# PINECONE + EMBEDDING SETUP
# =========================================
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "my-model-index")
PINECONE_NAMESPACE_PREFIX = os.getenv("PINECONE_NAMESPACE_PREFIX", "doc-ns")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "models/text-embedding-004")

pc = None
pn_index = None

if PINECONE_API_KEY:
    try:
        pc = Pinecone(api_key=PINECONE_API_KEY)
        pn_index = pc.Index(PINECONE_INDEX_NAME)
        print("Pinecone index loaded:", PINECONE_INDEX_NAME)
    except Exception as e:
        print("Pinecone init error:", e)
        pn_index = None
else:
    print("PINECONE_API_KEY not set; RAG disabled.")

if GOOGLE_API_KEY:
    try:
        genai.configure(api_key=GOOGLE_API_KEY)
        print("Gemini embeddings configured.")
    except Exception as e:
        print("Gemini configure error:", e)
else:
    print("GOOGLE_API_KEY not set; using deterministic fallback embeddings.")


def _get_namespace(username: str) -> str:
    prefix = PINECONE_NAMESPACE_PREFIX or "doc-ns"
    return f"{prefix}-{username}"


def _chunk_text(text: str, max_chars: int = 800, overlap: int = 200):
    """Simple character-based chunking for RAG."""
    text = (text or "").strip()
    if not text:
        return []

    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        chunk = text[start:end]
        chunks.append(chunk)
        if end == n:
            break
        start = end - overlap
        if start < 0:
            start = 0
    return chunks


def _embed_text(text: str):
    """Return a single embedding vector for text."""
    text = (text or "").strip()
    if not text:
        # default dimension (rough) if nothing
        return [0.0] * 96

    # Prefer Gemini embeddings if configured
    if GOOGLE_API_KEY:
        try:
            resp = genai.embed_content(
                model=GEMINI_EMBED_MODEL,
                content=text,
                task_type="retrieval_document",
            )
            return resp["embedding"]
        except Exception as e:
            print("Gemini embedding error:", e)

    # Fallback: deterministic pseudo-embedding using SHA-256
    h = hashlib.sha256(text.encode("utf-8")).digest()
    # Expand 32 bytes to 96 float values
    return [(b / 255.0) for b in h] * 3


def index_document_in_pinecone(username: str, doc_id: str, doc_name: str, text: str, summary: str):
    """Index document chunks into Pinecone for RAG.

    Safe: if Pinecone isn't configured, it just returns without breaking flow.
    """
    if not pn_index:
        return

    try:
        namespace = _get_namespace(username)
        full_text = (text or "").strip()
        if not full_text:
            # If text missing (e.g. image-only), index summary as content
            full_text = (summary or "").strip()
        if not full_text:
            return

        chunks = _chunk_text(full_text)
        if not chunks:
            return

        vectors = []
        for i, chunk in enumerate(chunks):
            vec_id = f"{username}:{doc_id}:{i}"
            emb = _embed_text(chunk)
            vectors.append(
                {
                    "id": vec_id,
                    "values": emb,
                    "metadata": {
                        "username": username,
                        "doc_id": doc_id,
                        "doc_name": doc_name,
                        "chunk_index": i,
                        "text": chunk[:2000],  # metadata size limit safety
                    },
                }
            )

        if vectors:
            pn_index.upsert(
                vectors=vectors,
                namespace=namespace,
            )
            print(f"Indexed {len(vectors)} chunks for doc {doc_id} in ns={namespace}")
    except Exception as e:
        print("Pinecone index_document error:", e)


def build_rag_context(username: str, doc_id: str, question: str, top_k: int = 6) -> str:
    """Query Pinecone for the given document + question and return concatenated context."""
    if not pn_index:
        return ""

    try:
        namespace = _get_namespace(username)
        q_emb = _embed_text(question)
        res = pn_index.query(
            vector=q_emb,
            top_k=top_k,
            include_metadata=True,
            namespace=namespace,
            filter={"username": username, "doc_id": doc_id},
        )

        matches = res.get("matches", []) if isinstance(res, dict) else getattr(res, "matches", [])
        if not matches:
            return ""

        pieces = []
        for m in matches:
            md = m.get("metadata") or {}
            txt = md.get("text") or ""
            if txt:
                pieces.append(txt)
        return "\n\n".join(pieces)
    except Exception as e:
        print("Pinecone RAG query error:", e)
        return ""


# =========================================
# SQLite Setup
# =========================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users(
            username TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions(
            token TEXT PRIMARY KEY,
            username TEXT NOT NULL,
            created_at REAL NOT NULL
        )
        """
    )

    conn.commit()
    conn.close()


init_db()

# =========================================
# User + Session Helpers
# =========================================
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()


def save_user(username, password, role):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO users(username, password_hash, role) VALUES (?, ?, ?)",
        (username, hash_password(password), role),
    )
    conn.commit()
    conn.close()


def get_user(username):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT username, password_hash, role FROM users WHERE username=?", (username,))
    row = cur.fetchone()
    conn.close()
    if not row:
        return None
    return {"username": row[0], "password_hash": row[1], "role": row[2]}


def save_session(token, username):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO sessions(token, username, created_at) VALUES (?, ?, ?)",
        (token, username, time.time()),
    )
    conn.commit()
    conn.close()


def get_user_from_token():
    token = request.headers.get("X-Session-Token", "").strip()
    if not token:
        return None
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT username FROM sessions WHERE token=?", (token,))
    row = cur.fetchone()
    conn.close()
    return row[0] if row else None


# =========================================
# PRETTY SUMMARY FORMATTER (Option A: replace raw summary)
# =========================================
def format_summary_pretty(raw_summary: str, doc_kind: str = "document") -> str:
    """Use LLM to reformat the summary into numbered sections + bullets + emojis.

    If LLM fails, fall back to raw_summary.
    """
    raw_summary = (raw_summary or "").strip()
    if not raw_summary:
        return ""

    # If it's an error message, don't try to pretty-format
    if raw_summary.startswith("(Summary Error"):
        return raw_summary

    prompt = f"""
You are a senior technical writer for software teams.

Reformat the FOLLOWING SUMMARY into a very readable structure.

Document type: {doc_kind}

RULES:
- Use EXACTLY these top-level headings (markdown style):
  1. Executive Summary
  2. KPIs & Metrics
  3. Trends
  4. Issues / Warnings
- Under each heading, use bullet points like:
  • ...
  - ...
- Use emojis for emphasis:
  - 📈 for positive trends
  - ⚠️ for warnings
  - 🔥 for critical issues
- If you don't know something, say "Not explicitly stated."
- Keep it concise but complete for busy software engineers.

RAW SUMMARY:
{raw_summary}
""".strip()

    try:
        formatted = llmchat([{"role": "user", "content": prompt}])
        formatted = (formatted or "").strip()
        return formatted or raw_summary
    except LLMError as e:
        print("Pretty-summary LLMError:", e)
        return raw_summary
    except Exception as e:
        print("Pretty-summary error:", e)
        return raw_summary


# =========================================
# MEMORY — Global Document Store
# =========================================
USER_DOCS = {}
USER_CHATS = {}

# =========================================
# AUTH ROUTES
# =========================================
@app.post("/register")
def register():
    data = request.get_json()
    username = data.get("username", "").strip()
    password = data.get("password", "").strip()
    role = data.get("role", "developer")

    if not username or not password:
        return jsonify({"detail": "Username and password required"}), 400

    if get_user(username):
        return jsonify({"detail": "User already exists"}), 400

    save_user(username, password, role)
    token = str(uuid.uuid4())
    save_session(token, username)

    USER_DOCS[username] = {}
    USER_CHATS[username] = {}

    return jsonify({"token": token, "username": username, "role": role})


@app.post("/login")
def login():
    data = request.get_json()
    username = data.get("username", "").strip()
    password = data.get("password", "").strip()

    user = get_user(username)
    if not user:
        return jsonify({"detail": "Invalid username"}), 401

    if user["password_hash"] != hash_password(password):
        return jsonify({"detail": "Invalid password"}), 401

    token = str(uuid.uuid4())
    save_session(token, username)

    USER_DOCS.setdefault(username, {})
    USER_CHATS.setdefault(username, {})

    return jsonify({"token": token, "username": username, "role": user["role"]})


# =========================================
# LIST DOCUMENTS
# =========================================
@app.get("/documents")
def list_documents():
    username = get_user_from_token()
    if not username:
        return jsonify({"detail": "Unauthorized"}), 401

    docs = USER_DOCS.get(username, {})
    return jsonify(
        {
            "documents": [
                {
                    "id": d_id,
                    "name": d["name"],
                    "summary": d.get("summary", ""),
                }
                for d_id, d in docs.items()
            ]
        }
    )


# =========================================
# SHARED HELPERS FOR UPLOADS (SINGLE)
# =========================================
def _analysis_prompt(combined: str) -> str:
    return f"""
You are analyzing one or more support/product dashboards or business documents.

Use ONLY the OCR + VISION below. Ignore glitches and model error messages.

OCR + VISION:
{combined}

Return a SHORT markdown report with these sections:

## Key KPIs
- bullet points for the main metrics

## Trends
- bullet points for any noticeable up/down or stable trends

## Real Warnings
- bullet points ONLY for serious issues or risks
- if no major risks, write: "- No critical issues detected."
""".strip()


def process_pdf_document(username: str, filename: str, raw: bytes, doc_hash: str):
    """Process a single PDF file."""
    extracted_text, images = extract_from_pdf(raw)
    ocr_texts = ocr_images(images)
    vision_texts = [vision_analyze(img) for img in images]

    # RAW summary from your main summarizer
    try:
        raw_summary = summarize_document(extracted_text, ocr_texts + vision_texts)
    except LLMError as e:
        raw_summary = f"(Summary Error: {e})"

    # Pretty-format summary (Option A: REPLACE raw)
    summary = format_summary_pretty(raw_summary, doc_kind="PDF document")

    combined = "\n\n".join([f"OCR:\n{o}\n\nVISION:\n{v}" for o, v in zip(ocr_texts, vision_texts)])
    prompt = _analysis_prompt(combined)
    try:
        analysis = llmchat([{"role": "user", "content": prompt}])
    except LLMError as e:
        analysis = f"(Analysis Error: {e})"

    doc_id = str(uuid.uuid4())
    USER_DOCS.setdefault(username, {})
    USER_DOCS[username][doc_id] = {
        "id": doc_id,
        "name": filename,
        "summary": summary,
        "analysis": analysis,
        "text": extracted_text,
        "ocr_texts": ocr_texts,
        "vision_texts": vision_texts,
        "images": images,
        "doc_hash": doc_hash,
    }

    # RAG indexing
    index_document_in_pinecone(username, doc_id, filename, extracted_text, summary)

    return doc_id, summary, analysis


def process_image_document(username: str, filename: str, raw: bytes, doc_hash: str):
    """Process a single image file."""
    img = process_image(raw)
    extracted_text = ""
    ocr_texts = [img["ocr_text"]]
    vision_texts = [img["vision_text"]]
    raw_summary = img["summary"]
    # Pretty-format image summary too
    summary = format_summary_pretty(raw_summary, doc_kind="dashboard image")
    images = [raw]

    combined = "\n\n".join([f"OCR:\n{o}\n\nVISION:\n{v}" for o, v in zip(ocr_texts, vision_texts)])
    prompt = _analysis_prompt(combined)
    try:
        analysis = llmchat([{"role": "user", "content": prompt}])
    except LLMError as e:
        analysis = f"(Analysis Error: {e})"

    doc_id = str(uuid.uuid4())
    USER_DOCS.setdefault(username, {})
    USER_DOCS[username][doc_id] = {
        "id": doc_id,
        "name": filename,
        "summary": summary,
        "analysis": analysis,
        "text": extracted_text,
        "ocr_texts": ocr_texts,
        "vision_texts": vision_texts,
        "images": images,
        "doc_hash": doc_hash,
    }

    # RAG indexing — use summary as content for images
    index_document_in_pinecone(username, doc_id, filename, extracted_text, summary)

    return doc_id, summary, analysis


# =========================================
# HELPERS: COMBINED MULTI-PDF / MULTI-IMAGE
# =========================================
def process_combined_pdfs(username: str, files):
    """Combine multiple PDFs into one logical document and process."""
    all_text = ""
    all_images = []
    all_raw = b""

    names = []

    # IMPORTANT: we must read from beginning, so ensure file pointers are at start
    for file in files:
        file.stream.seek(0)
        raw = file.read()
        if not raw:
            continue
        name = file.filename or "document.pdf"
        names.append(name)
        all_raw += raw

        text, imgs = extract_from_pdf(raw)
        all_text += (text or "") + "\n\n"
        all_images.extend(imgs)

    if not all_raw:
        raise ValueError("No valid PDF content")

    ocr_texts = ocr_images(all_images)
    vision_texts = [vision_analyze(img) for img in all_images]

    try:
        raw_summary = summarize_document(all_text, ocr_texts + vision_texts)
    except LLMError as e:
        raw_summary = f"(Summary Error: {e})"

    summary = format_summary_pretty(raw_summary, doc_kind="combined PDF set")

    combined = "\n\n".join([f"OCR:\n{o}\n\nVISION:\n{v}" for o, v in zip(ocr_texts, vision_texts)])
    prompt = _analysis_prompt(combined)
    try:
        analysis = llmchat([{"role": "user", "content": prompt}])
    except LLMError as e:
        analysis = f"(Analysis Error: {e})"

    doc_id = str(uuid.uuid4())
    doc_name = f"{len(names)} PDFs: " + ", ".join(names[:3]) + ("..." if len(names) > 3 else "")
    doc_hash = hashlib.sha256(all_raw).hexdigest()

    USER_DOCS.setdefault(username, {})
    USER_DOCS[username][doc_id] = {
        "id": doc_id,
        "name": doc_name,
        "summary": summary,
        "analysis": analysis,
        "text": all_text,
        "ocr_texts": ocr_texts,
        "vision_texts": vision_texts,
        "images": all_images,
        "doc_hash": doc_hash,
    }

    index_document_in_pinecone(username, doc_id, doc_name, all_text, summary)

    # blockchain audit
    try:
        record_audit(username, "upload", doc_hash)
        anchor_latest_merkle_root()
    except Exception as e:
        print("Blockchain audit error (combined PDFs):", e)

    return doc_id, doc_name, summary, analysis


def process_combined_images(username: str, files):
    """Combine multiple images into one logical document and process."""
    all_raw = b""
    images = []
    ocr_texts = []
    vision_texts = []
    summary_bits = []
    names = []

    for file in files:
        file.stream.seek(0)
        raw = file.read()
        if not raw:
            continue
        name = file.filename or "image"
        names.append(name)
        all_raw += raw

        img_res = process_image(raw)
        images.append(raw)
        ocr_texts.append(img_res["ocr_text"])
        vision_texts.append(img_res["vision_text"])
        summary_bits.append(img_res["summary"])

    if not all_raw:
        raise ValueError("No valid image content")

    # Build synthetic text for RAG from image summaries + OCR
    all_text_parts = []
    for idx, (s, o) in enumerate(zip(summary_bits, ocr_texts)):
        all_text_parts.append(f"Image {idx+1} summary:\n{s}\n\nOCR:\n{o}\n")
    all_text = "\n\n".join(all_text_parts)

    try:
        raw_summary = summarize_document(all_text, ocr_texts + vision_texts)
    except LLMError as e:
        raw_summary = f"(Summary Error: {e})"

    summary = format_summary_pretty(raw_summary, doc_kind="combined image set")

    combined = "\n\n".join([f"OCR:\n{o}\n\nVISION:\n{v}" for o, v in zip(ocr_texts, vision_texts)])
    prompt = _analysis_prompt(combined)
    try:
        analysis = llmchat([{"role": "user", "content": prompt}])
    except LLMError as e:
        analysis = f"(Analysis Error: {e})"

    doc_id = str(uuid.uuid4())
    doc_name = f"{len(names)} images: " + ", ".join(names[:3]) + ("..." if len(names) > 3 else "")
    doc_hash = hashlib.sha256(all_raw).hexdigest()

    USER_DOCS.setdefault(username, {})
    USER_DOCS[username][doc_id] = {
        "id": doc_id,
        "name": doc_name,
        "summary": summary,
        "analysis": analysis,
        "text": all_text,
        "ocr_texts": ocr_texts,
        "vision_texts": vision_texts,
        "images": images,
        "doc_hash": doc_hash,
    }

    index_document_in_pinecone(username, doc_id, doc_name, all_text, summary)

    # blockchain audit
    try:
        record_audit(username, "upload", doc_hash)
        anchor_latest_merkle_root()
    except Exception as e:
        print("Blockchain audit error (combined images):", e)

    return doc_id, doc_name, summary, analysis


# =========================================
# SINGLE ENDPOINT /upload  (multi-files supported)
# =========================================
@app.post("/upload")
def upload():
    username = get_user_from_token()
    if not username:
        return jsonify({"detail": "Unauthorized"}), 401

    # Support multi-file
    files = request.files.getlist("file")
    files = [f for f in files if f and f.filename]
    if not files:
        return jsonify({"detail": "No file uploaded"}), 400

    # Detect types
    pdf_files = [f for f in files if f.filename.lower().endswith(".pdf")]
    img_files = [
        f
        for f in files
        if f.filename.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"))
    ]

    # Mixed PDFs + images in same upload = not supported
    if pdf_files and img_files:
        return jsonify({"detail": "Upload either only PDFs or only images in one batch."}), 400

    # PDFs only
    if pdf_files:
        if len(pdf_files) == 1:
            file = pdf_files[0]
            file.stream.seek(0)
            raw = file.read()
            if not raw:
                return jsonify({"detail": "Empty file"}), 400
            filename = file.filename
            doc_hash = hashlib.sha256(raw).hexdigest()
            doc_id, summary, analysis = process_pdf_document(username, filename, raw, doc_hash)
            # blockchain audit
            try:
                record_audit(username, "upload", doc_hash)
                anchor_latest_merkle_root()
            except Exception as e:
                print("Blockchain audit error (single PDF):", e)

            return jsonify(
                {
                    "doc_id": doc_id,
                    "doc_name": filename,
                    "summary": summary,
                    "analysis": analysis,
                }
            )
        else:
            # Combined multi-PDF
            try:
                doc_id, doc_name, summary, analysis = process_combined_pdfs(username, pdf_files)
            except ValueError as e:
                return jsonify({"detail": str(e)}), 400
            return jsonify(
                {
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "summary": summary,
                    "analysis": analysis,
                }
            )

    # Images only
    if img_files:
        if len(img_files) == 1:
            file = img_files[0]
            file.stream.seek(0)
            raw = file.read()
            if not raw:
                return jsonify({"detail": "Empty file"}), 400
            filename = file.filename
            doc_hash = hashlib.sha256(raw).hexdigest()
            doc_id, summary, analysis = process_image_document(username, filename, raw, doc_hash)
            # blockchain audit
            try:
                record_audit(username, "upload", doc_hash)
                anchor_latest_merkle_root()
            except Exception as e:
                print("Blockchain audit error (single image):", e)

            return jsonify(
                {
                    "doc_id": doc_id,
                    "doc_name": filename,
                    "summary": summary,
                    "analysis": analysis,
                }
            )
        else:
            try:
                doc_id, doc_name, summary, analysis = process_combined_images(username, img_files)
            except ValueError as e:
                return jsonify({"detail": str(e)}), 400
            return jsonify(
                {
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "summary": summary,
                    "analysis": analysis,
                }
            )

    return jsonify({"detail": "Only PDFs and images are supported."}), 400


# =========================================
# CHAT WITH RAG
# =========================================
@app.post("/chat")
def chat():
    username = get_user_from_token()
    if not username:
        return jsonify({"detail": "Unauthorized"}), 401

    data = request.get_json()
    doc_id = data.get("doc_id")
    question = data.get("question", "").strip()

    if not doc_id or not question:
        return jsonify({"detail": "Missing doc_id or question"}), 400

    docs = USER_DOCS.get(username, {})
    if doc_id not in docs:
        return jsonify({"detail": "Document not found"}), 404

    doc = docs[doc_id]

    # RAG context from Pinecone (for that specific doc)
    rag_context = build_rag_context(username, doc_id, question)

    # Base context (OCR + vision + summary)
    base_context_parts = []
    base_context_parts.extend(doc.get("ocr_texts") or [])
    base_context_parts.extend(doc.get("vision_texts") or [])
    if doc.get("summary"):
        base_context_parts.append("DOCUMENT SUMMARY:\n" + doc["summary"])

    if rag_context:
        base_context_parts.append("RAG CONTEXT:\n" + rag_context)

    context = "\n\n".join(base_context_parts) if base_context_parts else rag_context

    history = USER_CHATS[username].setdefault(doc_id, [])

    try:
        answer = answer_question_with_context(context, question, history)
    except LLMError as e:
        answer = f"(Chat Error: {e})"

    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})

    # blockchain audit for chat
    try:
        doc_hash = doc.get("doc_hash", "")
        record_audit(username, "chat", doc_hash)
    except Exception as e:
        print("Blockchain audit error (chat):", e)

    return jsonify({"answer": answer})


# =========================================
# COMPARE DOCUMENTS
# =========================================
@app.post("/compare")
def compare_route():
    username = get_user_from_token()
    if not username:
        return jsonify({"detail": "Unauthorized"}), 401

    ids = request.get_json().get("doc_ids", [])
    if len(ids) < 2:
        return jsonify({"detail": "Need at least 2 documents"}), 400

    docs = USER_DOCS.get(username, {})
    collected = []

    for did in ids:
        if did not in docs:
            return jsonify({"detail": f"Document {did} missing"}), 404

        d = docs[did]
        collected.append(
            {
                "name": d["name"],
                "summary": d["summary"],
                "text_slice": (d["text"] or "")[:5000] if d.get("text") else "",
            }
        )

    try:
        report = compare_documents(collected)
    except LLMError as e:
        report = f"(Compare Error: {e})"

    return jsonify({"report": report})


# =========================================
# STATIC ROUTES
# =========================================
@app.get("/")
def root():
    return send_from_directory("static", "login.html")


@app.get("/login")
def login_static():
    return send_from_directory("static", "login.html")


@app.get("/login.html")
def login_html():
    return send_from_directory("static", "login.html")


@app.get("/main")
def main_redirect():
    return send_from_directory("static", "main.html")


@app.get("/main.html")
def main_html():
    return send_from_directory("static", "main.html")


@app.get("/home")
def home_redirect():
    return send_from_directory("static", "main.html")


# =========================================
# RUN
# =========================================
if __name__ == "__main__":
    print("Flask backend running with RAG + multi-upload + blockchain + pretty summaries...")
    app.run(port=8000, debug=True)
