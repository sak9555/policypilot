"""answer(question) -> grounded answer with citations, or a refusal. Every answer sentence is checked against its cited chunks."""
import re
from .text import terms, sentences
from . import llm, gate as _gate

DISCLAIMER = "Information from the loaded policy documents only. Not financial or legal advice; confirm with the bank."
ADVICE = re.compile(r"\b(should i (invest|buy|sell)|which (stock|mutual fund|share)|best returns?|diagnose)\b", re.I)


def supported(sentence, chunks, need=0.6):
    st = set(terms(re.sub(r"\[\d+\]", " ", sentence)))
    if not st:
        return True
    return any(len(st & set(terms(c["text"]))) / len(st) >= need for c in chunks)


def _extractive(question, chunks, context=None):
    qt = set(terms(question))
    ct = set(terms(context)) - qt if context else set()   # words only the previous question had count for less, so the answer follows the NEW question
    cand = []
    for ci, c in enumerate(chunks):
        for si, s in enumerate(sentences(c["text"])):
            st = set(terms(s))
            ov = len(qt & st) + 0.3 * len(ct & st)
            cand.append((ov + (0.5 if ci == 0 else 0), ci, si, s))
    cand.sort(key=lambda x: -x[0])
    pick = [x for x in cand[:2] if x[0] > 0.5]
    pick.sort(key=lambda x: (x[1], x[2]))
    return " ".join(f"{s} [{ci + 1}]" for _, ci, _, s in pick)


def answer(question, index, threshold, k=3, use_llm=True, gate=None, mode="hybrid", context=None):
    question = " ".join(str(question).split())
    if ADVICE.search(question):
        return {"status": "REFUSED", "answer": "I can't answer that from the loaded documents. I don't give personal investment or medical advice.",
                "citations": [], "evidence": 0.0, "disclaimer": DISCLAIMER}
    hits = index.search(question, k=k, mode=mode, context=context)
    top = hits[0][0]
    gq = f"{context} {question}" if context else question   # for a follow-up, judge and answer using the resolved question
    ev = index.evidence(gq, top)
    p_ans = None
    if gate is not None:  # learned gate (v2): refuse when the probability that the documents contain the answer is below the gate threshold
        p_ans = _gate.prob(gate["model"], _gate.features(gq, index, gate["model"].get("features")))
        refuse = p_ans < gate["threshold"]
    else:                 # v1: one hand-made evidence score against a fixed threshold
        refuse = ev < threshold
    if refuse:
        return {"status": "REFUSED", "answer": "I can't find this in the loaded documents, so I won't guess. Try rephrasing, or ask the bank directly.",
                "citations": [], "evidence": round(ev, 3), "p_answerable": None if p_ans is None else round(p_ans, 3), "disclaimer": DISCLAIMER}
    chunks = [index.chunks[i] for i, _ in hits]
    mode, text = "extractive", None
    if use_llm and llm.enabled():
        try:
            text, mode = llm.generate(question, chunks), "llm"
        except Exception:
            text = None
    if text is None:
        text, mode = _extractive(question, chunks, context), "extractive"
    if not text or "NOT_ENOUGH_EVIDENCE" in text:
        return {"status": "REFUSED", "answer": "The documents do not contain enough evidence to answer this.", "citations": [], "evidence": round(ev, 3), "disclaimer": DISCLAIMER}
    unsupported = [s for s in sentences(text) if not supported(s, chunks)]
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 0 < int(n) <= len(chunks)}) or [1]
    return {"status": "ANSWERED" if not unsupported else "ANSWERED_WITH_WARNING", "answer": text, "mode": mode, "evidence": round(ev, 3),
            "unsupported_sentences": unsupported,
            "citations": [{"n": n, "id": chunks[n - 1]["id"], "source": chunks[n - 1]["title"], "section": chunks[n - 1]["section"], "text": chunks[n - 1]["text"]} for n in cited],
            "retrieved": [index.chunks[i]["id"] for i, _ in hits], "disclaimer": DISCLAIMER}
