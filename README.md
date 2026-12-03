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

## Version 2: learned refusal gate, tested on questions I had not looked at
**Problem found in v1:** retrieval put the right passage first for most questions, but the single "evidence" number refused 4 of 16 answerable questions. 
**Change:** `src/gate.py` replaces the one number with a small logistic regression over 7 signals (term coverage, TF-IDF cosine, BM25, rank margin, best-sentence coverage, the v1 score, and the share of the question's rare words that the passage lacks). Weights are plain JSON in `models/gate.json`.

**How it was tested (so the numbers can be trusted):**
1. Development set 1: `eval/questions.json` (44 questions, from v1).
2. I wrote a second set (`questions_heldout.json`, 50 questions) and ran the first gate on it **once**. Result: no clear gain, and both versions answered banking questions that the documents do not cover (e.g. "interest on a fixed deposit"). Because I had now seen those results, that set became **development set 2** (`reports/metrics_round2_dev_first_gate.json`), and I added the missing-words signal.
3. I wrote a **final test set** (`questions_final.json`, 50 questions: 36 answerable, 14 not in the documents, 8 of those banking-related but absent) *before* training the final gate, and ran it once.

![final comparison](reports/final_comparison.png)

| Final test, 50 new questions | v1 (threshold 0.42) | v1 (re-tuned 0.51) | **v2 learned gate** |
|---|---|---|---|
| Answerable: answered with the right citation (of 36) | 34 | 32 | **35** |
| Not in documents: refused (of 14) | 9 | **11** | 10 |
| Total behaving correctly (of 50) | 43 | 43 | **45** |

Retrieval on the same 36 questions: hit@1 0.94, hit@3 0.97, MRR 0.96 (BM25 and hybrid tied; TF-IDF 0.92 / 0.97 / 0.95).

### Honest reading of v2
- **The gain is small and inside the noise.** 45 vs 43 correct out of 50; the 95% intervals overlap heavily. v1 vs v2 is mostly a different point on the same answer-more vs refuse-more trade-off, not a clear win.
- **The real remaining weakness:** 4 of the 8 banking-related questions that are *not* in the documents (loan statement fee, removing a co-applicant, travel insurance, senior-citizen rates) are still answered with an unrelated passage. Word-overlap signals cannot tell "a paraphrase" from "a topic the documents never mention". The proper fix is semantic embeddings, which need a model download (supported automatically if `sentence-transformers` is installed, but not tested here).
- Pseudo-relevance feedback (`Index(prf=...)`) was tried and gave no gain on development questions, so it is off by default.
- Same limits as v1: fictional documents, questions written by the same person, small sets, no real bank policies.

## Version 3: conversation memory, semantic retrieval, upload, and a stricter gate (tested on 50 new questions and 12 new conversations)
**What I wanted to fix:** v2 still answered some banking questions the documents do not cover, and a follow-up like "Where will I see it?" had no topic of its own.

**What was added**
| Piece | What it does |
|---|---|
| Conversation memory (`src/chat.py`) | A follow-up is detected (short, starts with "and / what about", or uses "it / they / that") and resolved with the previous question: retrieval blends in the previous question at half weight, and the answer follows the **new** question. A self-contained question, or one made only of words the documents have never seen, is never mixed with the old topic |
| LSA semantic retriever (`mode="hybrid3"`) | Offline "latent semantic" similarity (SVD of TF-IDF) fused with BM25 and TF-IDF. A light stand-in for neural embeddings; **off by default** because it did not clear the bar I set in advance (below) |
| Two new refusal signals | adjacent word pairs of the question found in the passage ("travel insurance" is absent even when "insurance" is present), and LSA similarity. Gate file: `models/gate_v3.json` |
| Document upload | `Index` can add a `.md`/`.txt` file to the running index (`POST /documents`); tested at the code level |
| Sessions in the API | `/ask` accepts a `session_id`; the page sends one per browser tab |

**How it was tested (rules fixed before looking):**
1. Everything written for v1 and v2 (144 questions) became **development data**.
2. I wrote a **new test set before changing any code** (`eval/questions_v3.json`: 35 answerable, 10 banking-related but absent, 5 off-topic; `eval/dialogues_v3.json`: 12 two-question conversations) and saved its fingerprint in `eval/FROZEN_v3.txt`.
3. Rule fixed in advance: LSA or a new gate becomes the default only if it clearly wins on the development data.
4. `python -m src.evaluate_v3` was then run on the new files.

![v3 comparison](reports/v3_comparison.png)

| New test, 50 questions | Answerable, right citation (of 35) | Absent but banking-related, refused (of 10) | Off-topic refused (of 5) | **Total correct (of 50)** |
|---|---|---|---|---|
| v1 single threshold 0.42 | 25 | 3 | 5 | 33 |
| v1 re-tuned on 144 dev questions | 23 | 8 | 5 | 36 |
| **v2 learned gate (shipped default)** | 27 | 5 | 5 | **37** |
| v2 signals retrained on 144 dev questions | 20 | 9 | 5 | 34 |
| v3 gate (9 signals, 144 dev questions) | 22 | 8 | 5 | 35 |

| Conversations (second question only makes sense with the first), 12 | without memory | with memory |
|---|---|---|
| Right passage ranked first | 6 | 8 |
| Right passage in top 3 | 8 | 11 |
| Answered with the right citation | 7 | 10 |

Retrieval on the 35 answerable questions (hit@1 / MRR): BM25 0.80 / 0.883, TF-IDF 0.77 / 0.869, LSA alone 0.77 / 0.879, hybrid 0.80 / 0.883, hybrid + LSA 0.83 / 0.898.

### Honest reading of v3
- **Conversation memory is the one clear gain:** correct cited answers to follow-ups went from 7 to 10 of 12 (right passage in the top 3: 8 to 11). Only 12 conversations, written by one person, so treat it as a solid sign, not a benchmark.
- **The new gate did not win.** The 9-signal gate refuses more of the missing topics (8 of 10 vs 5 of 10 for v2) but also refuses more answerable questions (22 vs 27). It is a different point on the same trade-off, and all five variants sit inside overlapping 95% intervals (33 to 37 of 50). That is why v2 stays the default; `POLICYPILOT_GATE=models/gate_v3.json` switches the API to the stricter gate if you prefer fewer wrong answers over fewer refusals.
- **LSA retrieval is not a proven gain.** It was +0.002 MRR on the development questions (below my bar of +0.01) and +0.015 on the new test, which is one question out of 35. It stays off by default.
- **The second evaluation run:** the first run of `evaluate_v3` gave 11 of 12 cited answers with memory. Unit tests then exposed two bugs (the answer sentence followed the old topic, and a short off-topic question such as "speed of light" was treated as a follow-up). I fixed both and ran the evaluation again, which gave 10 of 12. The first run is kept in `reports/metrics_v3_first_run.json`. The refusal results did not change between the runs.
- One trivial off-topic question ("What is the capital of Australia?") also appears in the first development set. Every variant refuses it, so it cannot move any result.
- Same limits as before: fictional documents, questions written by the same person, small sets. The upload endpoint has no login and keeps documents in memory only. The API code (sessions and upload) was syntax-checked but the server was not started in the build environment; the retrieval, memory, gate and upload logic are covered by the 15 tests.

## Run it (Windows, VS Code, PowerShell)
```powershell
cd policypilot
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt      # includes reportlab, used only by the PDF test
python -m src.make_sample_corpus     # writes the demo documents into data\docs
python -m src.evaluate               # v1 metrics + reports\report.png + models\config.json
python -m src.train_gate             # v2: train the refusal gate on the development questions
python -m src.evaluate_final         # v2: score v1 vs v2 on the v2 final set
python -m src.train_gate --v3        # v3: train the 9-signal gate and the control gate
python -m src.evaluate_v3            # v3: the evaluation on the new files
python -m pytest -q tests           # 15 tests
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
src/chat.py     conversation memory      src/evaluate_v3.py   the v3 evaluation
api/main.py     FastAPI /health /ask /documents      web/index.html  chat page      tests/   15 tests (incl. PDF ingestion, memory, upload and a check that the evaluation sets do not overlap)
```

## Roadmap
- [x] Layer 1 – ingestion, hybrid retrieval, citations, refusal, evaluation, API, page
- [ ] Layer 2 – real documents + embeddings; show whether hybrid beats single methods
- [x] Layer 3 – learned refusal gate, tested on a final set (small gain; query expansion tried, no gain)
- [~] Layer 3b – offline semantic (LSA) retrieval and bigram signal tried: no clear gain; neural embeddings still untried
- [x] Layer 4a – conversation memory, document upload (code level), session API
- [ ] Layer 4b – deploy on Render; login for the upload page; real documents

*Limitations: fictional sample policy; small evaluation; LLM path untested offline; not a substitute for professional advice.*
