import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from fastapi import UploadFile, File, HTTPException
from collections import OrderedDict
from src.ingest import load_chunks, chunks_from_text
from src.retrieve import Index, add_documents
from src.chat import Session
from src.answer import answer
from src import llm, gate as G

app = FastAPI(title="PolicyPilot API", version="3.0", description="Answers only from loaded policy documents, with citations. Not advice.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
INDEX = Index(load_chunks(os.path.join(ROOT, "data", "docs")))
try:
    THRESHOLD = json.load(open(os.path.join(ROOT, "models", "config.json")))["threshold"]
except Exception:
    THRESHOLD = 0.42
GATE = G.load(os.path.join(ROOT, os.environ.get("POLICYPILOT_GATE", "models/gate.json")))  # set POLICYPILOT_GATE=models/gate_v3.json for the stricter gate  # learned refusal gate (v2); falls back to the single threshold if the file is missing


SESSIONS = OrderedDict()   # conversation memory per browser tab, kept in memory only (lost on restart); capped so it cannot grow without limit
MAX_SESSIONS = 500


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=400)
    session_id: str | None = Field(default=None, max_length=64)


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(INDEX.chunks), "documents": sorted({c["source"] for c in INDEX.chunks}), "generation": "llm" if llm.enabled() else "extractive", "refusal": "learned gate" if GATE else "single threshold"}


@app.post("/ask")
def ask(a: Ask):
    if not a.session_id:
        return answer(a.question, INDEX, THRESHOLD, gate=GATE)
    s = SESSIONS.pop(a.session_id, None) or Session(INDEX, THRESHOLD, gate=GATE)
    s.index = INDEX                      # pick up documents uploaded since this session started
    SESSIONS[a.session_id] = s           # most recently used goes last
    while len(SESSIONS) > MAX_SESSIONS:
        SESSIONS.popitem(last=False)
    return s.ask(a.question)


@app.post("/documents")
async def upload(file: UploadFile = File(...)):
    """Add a .md or .txt document to the running index (in memory; not saved to disk, and not protected by a login - do not expose this publicly)."""
    global INDEX
    if not (file.filename or "").lower().endswith((".md", ".txt")):
        raise HTTPException(400, "only .md or .txt files")
    data = await file.read()
    if len(data) > 1_000_000:
        raise HTTPException(413, "file larger than 1 MB")
    new = chunks_from_text(file.filename, data.decode("utf-8", errors="ignore"))
    INDEX, added = add_documents(INDEX, new)
    return {"added_chunks": added, "total_chunks": len(INDEX.chunks)}
