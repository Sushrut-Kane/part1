# This section provides a high-level overview and usage notes for the backend.
# It describes the main workflow:
#   1. Uploading multiple PDFs.
#   2. Selecting a text region from a PDF.
#   3. Matching the selected text with other PDFs using FAISS for similarity search.
#   4. Generating insights from the matched results using Gemini LLM.
#   5. Generating audio from the insights using pyttsx3.
# It also lists required dependencies and important implementation notes, such as
# the use of PyMuPDF for region extraction, sentence-transformers and FAISS for embeddings and similarity,
# Gemini for LLM-based insights, and pyttsx3 for TTS.
# The comments emphasize that this is a reference implementation and production systems
# should add authentication, rate limiting, monitoring, and persistent storage.

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
from typing import List, Dict, Any
import os
import uuid
import tempfile
import shutil
import fitz  # PyMuPDF
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import json
import pyttsx3
from fastapi.middleware.cors import CORSMiddleware


# Initialize FastAPI app before any usage
app = FastAPI(title="PDF FAISS Gemini Backend")

# allow your frontend during development
origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Gemini import (google-genai)
# Make sure to set environment variable: GOOGLE_API_KEY or use application default credentials
try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except Exception:
    GENAI_AVAILABLE = False

# ---------------------------
# Configuration / Globals
# ---------------------------
UPLOAD_DIR = os.environ.get("PDF_UPLOAD_DIR", "./uploaded_pdfs")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# local embedding model (can be swapped with cloud embeddings)
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
embed_model = SentenceTransformer(EMBED_MODEL_NAME)
EMBED_DIM = embed_model.get_sentence_embedding_dimension()

# FAISS index and metadata store
faiss_index = None
metadata_store: List[Dict[str, Any]] = []  # same order as vectors in index

# Initialize Gemini if available
if GENAI_AVAILABLE:
    # If using API key: genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))
    genai.configure()

# ---------------------------
# Utility: PDF parse and region extract
# ---------------------------

def save_upload_file(upload_file: UploadFile, destination: str):
    with open(destination, "wb") as buffer:
        shutil.copyfileobj(upload_file.file, buffer)


def extract_text_from_pdf(pdf_path: str) -> Dict[int, str]:
    """Return dictionary page_no -> page_text (full page extraction)."""
    doc = fitz.open(pdf_path)
    pages = {}
    for pno in range(len(doc)):
        page = doc[pno]
        pages[pno] = page.get_text("text")
    doc.close()
    return pages


def extract_text_region(pdf_path: str, page_no: int, rect: List[float]) -> str:
    """rect = [x0, y0, x1, y1] in PDF coordinates. Returns text inside region."""
    doc = fitz.open(pdf_path)
    try:
        page = doc[page_no]
    except Exception as e:
        doc.close()
        raise
    r = fitz.Rect(rect)
    words = page.get_text("words")  # list of (x0, y0, x1, y1, word, block_no, line_no, word_no)
    selected = [w[4] for w in words if fitz.Rect(w[:4]).intersects(r)]
    doc.close()
    return " ".join(selected)

# ---------------------------
# Utility: chunking and cleaning
# ---------------------------

def simple_chunk_text(text: str, max_tokens: int = 200) -> List[str]:
    """Naive chunking by sentences/words to produce chunks roughly smaller than token threshold."""
    # split on sentences (very simple)
    sentences = [s.strip() for s in text.replace('\n', ' ').split('.') if s.strip()]
    chunks = []
    cur = []
    cur_len = 0
    for s in sentences:
        words = s.split()
        if cur_len + len(words) > max_tokens:
            if cur:
                chunks.append('. '.join(cur) + '.')
            cur = [s]
            cur_len = len(words)
        else:
            cur.append(s)
            cur_len += len(words)
    if cur:
        chunks.append('. '.join(cur) + '.')
    return chunks

# ---------------------------
# Build/Update FAISS index
# ---------------------------

def build_faiss_index(rebuild: bool = False):
    """Builds FAISS index from metadata_store. If index exists and rebuild False, skip."""
    global faiss_index, metadata_store
    if faiss_index is not None and not rebuild:
        return
    vectors = np.array([m['embedding'] for m in metadata_store]).astype('float32')
    if vectors.size == 0:
        faiss_index = None
        return
    index = faiss.IndexFlatL2(EMBED_DIM)
    index.add(vectors)
    faiss_index = index


def add_documents_to_store(docs: List[Dict[str, Any]]):
    """docs: list of {pdf_id, page_no, chunk_text}
       this computes embeddings and appends to metadata_store; rebuilds FAISS index after.
    """
    global metadata_store
    texts = [d['chunk_text'] for d in docs]
    emb = embed_model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    for i, d in enumerate(docs):
        metadata_store.append({
            'id': str(uuid.uuid4()),
            'pdf_id': d['pdf_id'],
            'page_no': d['page_no'],
            'chunk_text': d['chunk_text'],
            'embedding': emb[i].astype('float32').tolist()
        })
    # convert stored embeddings to numpy for faiss
    # keep it simple: rebuild full index
    # In production use incremental indexing or sharding
    for m in metadata_store:
        m['embedding'] = np.array(m['embedding'], dtype='float32')
    build_faiss_index(rebuild=True)

# ---------------------------
# Similarity search
# ---------------------------

def faiss_search(query_text: str, top_k: int = 10):
    if faiss_index is None:
        return []
    q_emb = embed_model.encode([query_text], convert_to_numpy=True).astype('float32')
    D, I = faiss_index.search(q_emb, top_k)
    results = []
    for dist, idx in zip(D[0], I[0]):
        if idx < 0:
            continue
        meta = metadata_store[idx]
        results.append({
            'score': float(dist),
            'pdf_id': meta['pdf_id'],
            'page_no': meta['page_no'],
            'text': meta['chunk_text'],
            'meta_id': meta['id']
        })
    return results

# ---------------------------
# Gemini call wrapper
# ---------------------------

def call_gemini(prompt: str, temperature: float = 0.2, max_output_tokens: int = 800) -> str:
    if not GENAI_AVAILABLE:
        raise RuntimeError("Gemini SDK not configured. Set up google-genai and credentials.")
    # Using google.generativeai quick pattern
    resp = genai.generate_text(prompt=prompt, model="gemini-2.5", temperature=temperature, max_output_tokens=max_output_tokens)
    return resp.text

# ---------------------------
# Audio generation (pyttsx3)
# ---------------------------

def text_to_speech_pyttsx3(text: str, out_path: str):
    engine = pyttsx3.init()
    # Optionally configure voice/rate here
    engine.save_to_file(text, out_path)
    engine.runAndWait()

# ---------------------------
# FastAPI endpoints
# ---------------------------
@app.get("/page_info/{pdf_id}/{page_no}")
async def page_info(pdf_id: str, page_no: int):
    pdf_path = os.path.join(UPLOAD_DIR, f"{pdf_id}.pdf")
    if not os.path.exists(pdf_path):
        raise HTTPException(status_code=404, detail="PDF not found")
    doc = fitz.open(pdf_path)
    try:
        page = doc[page_no]
        rect = page.rect
        # return page dimensions in PDF points (useful for frontend scaling)
        return {"width": rect.width, "height": rect.height}
    finally:
        doc.close()

class UploadResponse(BaseModel):
    pdf_id: str
    filename: str


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    # save file
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF allowed")
    pdf_id = str(uuid.uuid4())
    dest = os.path.join(UPLOAD_DIR, f"{pdf_id}.pdf")
    save_upload_file(file, dest)
    # optionally parse and chunk immediate
    pages = extract_text_from_pdf(dest)
    docs = []
    for pno, page_text in pages.items():
        chunks = simple_chunk_text(page_text)
        for c in chunks:
            docs.append({'pdf_id': pdf_id, 'page_no': pno, 'chunk_text': c})
    add_documents_to_store(docs)
    return UploadResponse(pdf_id=pdf_id, filename=file.filename)


class RegionSelect(BaseModel):
    pdf_id: str
    page_no: int
    rect: List[float]  # [x0,y0,x1,y1]


@app.post("/select_region")
async def select_region(region: RegionSelect):
    pdf_path = os.path.join(UPLOAD_DIR, f"{region.pdf_id}.pdf")
    if not os.path.exists(pdf_path):
        raise HTTPException(status_code=404, detail="PDF not found")
    text = extract_text_region(pdf_path, region.page_no, region.rect)
    # return extracted text to frontend; frontend can show highlight
    return {"extracted_text": text}


class MatchRequest(BaseModel):
    extracted_text: str
    top_k: int = 10


@app.post("/match_region")
async def match_region(req: MatchRequest):
    # Search FAISS for similar chunks across all PDFs
    results = faiss_search(req.extracted_text, top_k=req.top_k)
    # Optionally, combine results grouped by pdf_id
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        grouped.setdefault(r['pdf_id'], []).append(r)
    return {"matches": results, "grouped": grouped}


class InsightsRequest(BaseModel):
    matches: List[Dict[str, Any]]
    prompt_instructions: str = ""


@app.post("/generate_insights")
async def generate_insights(req: InsightsRequest):
    # Aggregate matched texts into a single context for the LLM
    context_parts = []
    for m in req.matches:
        context_parts.append(f"--- Source (pdf:{m['pdf_id']}, page:{m['page_no']}) ---\n{m['text']}\n")
    context = "\n".join(context_parts)

    # Build Gemini prompt using the user's required sections
    base_prompt = f"You are an analyst. You are given the following extracted and matched passages. Generate\n\nKey takeaways:\n-\n\n'Did you know?' facts:\n-\n\nContradictions / counterpoints:\n-\n\nExamples (short) and suggestions for graphs to visualize (x vs y or trends):\n-\n\nAlso, provide a short summary (3 sentences).\n\nContext start:\n{context}\nContext end:\n\nIf sections are not present, state 'No data found' briefly."
    if req.prompt_instructions:
        base_prompt = req.prompt_instructions + "\n\n" + base_prompt

    try:
        out = call_gemini(base_prompt)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"insights": out}


class AudioRequest(BaseModel):
    insights_text: str


@app.post("/generate_audio")
async def generate_audio(req: AudioRequest):
    safe_name = f"insights_{uuid.uuid4()}.mp3"
    out_path = os.path.join(tempfile.gettempdir(), safe_name)
    text_to_speech_pyttsx3(req.insights_text, out_path)
    return FileResponse(out_path, media_type="audio/mpeg", filename=safe_name)


# ---------------------------
# Serve uploaded PDFs endpoint
# ---------------------------
@app.get("/uploaded_pdfs/{pdf_id}.pdf")
async def download_uploaded(pdf_id: str):
    path = os.path.join(UPLOAD_DIR, f"{pdf_id}.pdf")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(path, media_type="application/pdf", filename=f"{pdf_id}.pdf")

# ---------------------------
# Minimal health endpoint
# ---------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "index_size": len(metadata_store)}

# ---------------------------
# Design notes / Production considerations
# ---------------------------
# - Authentication + Authorization: protect endpoints. Use JWT or API keys.
# - Storage: save PDFs in S3 or GCS, metadata in a DB (Postgres, Dynamo), and FAISS shards on disk or vector DB (Weaviate, Pinecone, Milvus).
# - Embeddings: use a managed embedding service for better quality & scale (OpenAI/Anthropic/Gemini embeddings, Vertex AI embeddings).
# - Chunking: use smarter chunking with sentence transformers tokenizers to respect model token limits.
# - Indexing: use FAISS IVF/IVF+PQ for large corpora; support incremental adds.
# - Retrieval augmentation: use reranking step (cross-encoder) for more accurate top-K.
# - Gemini usage: consider function-calling or JSON-schema responses for structured outputs (e.g., return a JSON with fields: key_takeaways[], facts[], contradictions[], graph_suggestions[]).
# - Audio: for production-quality TTS, consider Google Cloud TTS (SSML), Amazon Polly, or custom voice models; perform audio generation asynchronously (job queue) and store the result.
# - Observability: log requests, latencies, model usage, errors; monitor costs for Gemini calls.
# - Security: sanitize PDFs, limit file sizes, scan for PII if required.

# ---------------------------
# Example: how the frontend flow ties to these endpoints
# 1. Upload PDF -> POST /upload (returns pdf_id)
# 2. User opens viewer and selects region (frontend shows canvas), it sends /select_region with rect coordinates -> gets extracted_text
# 3. Frontend displays extracted text; user confirms -> frontend sends /match_region with extracted_text -> gets matches from other PDFs
# 4. Frontend shows matches grouped by pdf; user selects subset to include and requests insights -> sends /generate_insights with matches
# 5. Receive insights text and optionally request /generate_audio with insights_text -> receives audio file
