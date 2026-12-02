import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from src.ingest import load_chunks
from src.retrieve import Index
from src.answer import answer
from src import llm

app = FastAPI(title="PolicyPilot API", version="1.0", description="Answers only from loaded policy documents, with citations. Not advice.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
INDEX = Index(load_chunks(os.path.join(ROOT, "data", "docs")))
try:
    THRESHOLD = json.load(open(os.path.join(ROOT, "models", "config.json")))["threshold"]
except Exception:
    THRESHOLD = 0.42


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=400)


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(INDEX.chunks), "documents": sorted({c["source"] for c in INDEX.chunks}), "generation": "llm" if llm.enabled() else "extractive"}


@app.post("/ask")
def ask(a: Ask):
    return answer(a.question, INDEX, THRESHOLD)
