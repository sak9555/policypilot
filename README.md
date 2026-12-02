# 🧭 PolicyPilot — a policy assistant that cites its sources and says "I don't know"

> Information from the loaded documents only. Not financial or legal advice.

**Problem.** Borrowers and bank staff ask the same policy questions again and again (eligibility, charges, closure, grievance). A chatbot that guesses is dangerous in finance. PolicyPilot answers **only from the documents you load**, shows the **exact passage** it used, **checks every answer sentence against its sources**, and **refuses** when the evidence isn't there.

## How it works
```
question -> hybrid retrieval (BM25 + TF-IDF [+ embeddings if installed]) -> evidence score
         -> below threshold?  REFUSE
         -> above: extractive answer (default) or LLM answer (optional) -> every sentence checked against cited passages -> answer + citations
```
| Piece | Detail |
|---|---|
| Ingest | `.md`, `.txt`, `.pdf` -> citeable chunks (`document#section`) |
| Retrieval | BM25 + TF-IDF cosine fused; dense embeddings used automatically if `sentence-transformers` is installed |
| Refusal | Evidence score = question-term coverage + cosine of the best chunk. Threshold chosen on **dev** questions only |
| Faithfulness gate | Each answer sentence must be ≥ 60% supported by a cited chunk, otherwise flagged `ANSWERED_WITH_WARNING` |
| Safety | Personal investment or medical advice requests are refused |
| Optional LLM | Any OpenAI-compatible API through `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`. **Not tested in the offline build; test with your own key.** |

## Evaluation (`python -m src.evaluate`)
Corpus: **12 documents, 36 chunks of a fictional "Sample Bank" policy** (invented for the demo; not real bank or RBI rules). Questions: 32 in-scope (paraphrased, with a gold passage) + 12 out-of-scope, split alternately into dev (picks the threshold) and test (reported).

| Retrieval, all 32 in-scope questions | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| BM25 | 0.78 | 0.94 | 0.94 | 0.86 |
| TF-IDF | 0.78 | 0.94 | 0.94 | 0.86 |
| Hybrid | 0.78 | 0.94 | 0.94 | 0.86 |

| Answer behaviour, 22 test questions | Result |
|---|---|
| In-scope answered with the correct passage cited | 12 of 16 |
| In-scope refused (over-cautious) | 4 of 16 |
| Out-of-scope refused | 6 of 6 |

### Honest reading
- **Hybrid retrieval did not beat either single method here.** The corpus is tiny and my questions share words with it, so all three rank identically. The comparison becomes meaningful only on real, larger, messier documents; that is the next experiment, not a claim.
- **Refusing too often is the main weakness:** 4 of 16 answerable questions were refused (for example moratorium, escalation, cooling-off, lost card), mostly because the question uses different words than the document. Embeddings or query expansion are the planned fix.
- The same person wrote the corpus and the questions, and the test set is only 22 questions. Treat the numbers as a sanity check, not a benchmark.

## Run it (Windows, VS Code, PowerShell)
```powershell
cd policypilot
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.make_sample_corpus     # writes the demo documents into data\docs
python -m src.evaluate               # metrics + reports\report.png + models\config.json
python -m pytest -q tests
uvicorn api.main:app --reload        # http://127.0.0.1:8000/docs
```
Open `web\index.html`, click an example, and watch the citations. Click "Off-topic" and "Advice" to see refusals.

## Use REAL documents
1. Delete the sample files in `data\docs` and put in real public PDFs (for example RBI Fair Practices Code for lenders, a bank's published loan terms, or the CFPB consumer guides).
2. Write 30+ questions of your own in `eval\questions.json` with the gold chunk id (`filename#Section`, or `filename#p3.1` for PDFs) and 10+ out-of-scope questions.
3. `python -m src.evaluate` again, and update the tables with the real numbers.

## Layout
```
src/ingest.py   chunking      src/retrieve.py  BM25 + TF-IDF (+ dense)   src/answer.py   grounded answer + faithfulness gate + refusal
src/llm.py      optional LLM  src/evaluate.py  metrics and chart          src/make_sample_corpus.py   demo documents
api/main.py     FastAPI /health /ask      web/index.html  chat page      tests/   5 tests
```

## Roadmap
- [x] Layer 1 – ingestion, hybrid retrieval, citations, refusal, evaluation, API, page
- [ ] Layer 2 – real documents + embeddings; show whether hybrid beats single methods
- [ ] Layer 3 – reduce over-refusal with query expansion; add a re-ranker
- [ ] Layer 4 – deploy on Render; conversation memory; admin page to upload documents

*Limitations: fictional sample policy; small evaluation; LLM path untested offline; not a substitute for professional advice.*
