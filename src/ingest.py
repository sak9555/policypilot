"""Read .md / .txt / .pdf from a folder and cut them into citeable chunks (one per '## ' section, or ~110-word windows for PDFs)."""
import os, re, glob


def _md_chunks(path):
    src = os.path.splitext(os.path.basename(path))[0]
    raw = open(path, encoding="utf-8", errors="ignore").read()
    title = (re.search(r"^# (.+)$", raw, re.M) or [None, src])[1]
    parts = re.split(r"^## ", raw, flags=re.M)
    out = []
    for p in parts[1:]:
        head, _, body = p.partition("\n")
        out.append({"id": f"{src}#{head.strip()}", "source": src, "title": title, "section": head.strip(), "text": " ".join(body.split())})
    if not out:  # plain text without headings
        out += _windows(src, title, raw, page=None)
    return out


def _windows(src, title, text, page, size=110, overlap=25):
    w = text.split()
    out, i, n = [], 0, 0
    while i < len(w):
        chunk = " ".join(w[i:i + size])
        n += 1
        label = f"p{page}.{n}" if page else f"part{n}"
        out.append({"id": f"{src}#{label}", "source": src, "title": title, "section": f"page {page}" if page else label, "text": chunk})
        if i + size >= len(w):
            break
        i += size - overlap
    return out


def _pdf_chunks(path):
    from pypdf import PdfReader
    src = os.path.splitext(os.path.basename(path))[0]
    out = []
    for pn, page in enumerate(PdfReader(path).pages, 1):
        out += _windows(src, src.replace("_", " "), page.extract_text() or "", pn)
    return out


def load_chunks(folder="data/docs"):
    chunks = []
    for p in sorted(glob.glob(os.path.join(folder, "**", "*"), recursive=True)):
        ext = os.path.splitext(p)[1].lower()
        if ext == ".md":
            chunks += _md_chunks(p)
        elif ext == ".txt":
            src = os.path.splitext(os.path.basename(p))[0]
            chunks += _windows(src, src, open(p, encoding="utf-8", errors="ignore").read(), None)
        elif ext == ".pdf":
            chunks += _pdf_chunks(p)
    if not chunks:
        raise SystemExit(f"No documents in {folder}. Run: python -m src.make_sample_corpus   or add your own .md/.txt/.pdf files.")
    return chunks


def chunks_from_text(name, text):
    """Chunks for one uploaded document: '## ' sections if present, else ~110-word windows."""
    src = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(os.path.basename(name))[0])[:40] or "upload"
    title = (re.search(r"^# (.+)$", text, re.M) or [None, src])[1]
    parts = re.split(r"^## ", text, flags=re.M)
    out = []
    for p in parts[1:]:
        head, _, body = p.partition("\n")
        if body.strip():
            out.append({"id": f"{src}#{head.strip()}", "source": src, "title": title, "section": head.strip(), "text": " ".join(body.split())})
    return out or _windows(src, title, text, page=None)
