"""python -m src.evaluate_final   Score v1 (single evidence threshold, as shipped and re-tuned on all development questions) and v2 (learned gate) on the FINAL test set
(eval/questions_final.json: 36 answerable, 14 not, 8 of which are banking-related but absent from the documents), written before any of its answers were seen. Run it once, report what it says."""
import json, math, os
import numpy as np
from .ingest import load_chunks
from .retrieve import Index
from .answer import answer


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round((c - h) / d, 2), round((c + h) / d, 2))


def main(docs="data/docs", qfile="eval/questions_final.json", out="reports"):
    ix = Index(load_chunks(docs)); ids = [c["id"] for c in ix.chunks]
    Q = json.load(open(qfile, encoding="utf-8"))
    ins = [q for q in Q if q["gold"]]; oos = [q for q in Q if not q["gold"]]
    ret = {}
    for m in ("bm25", "tfidf", "hybrid"):
        r = np.array([[ids[i] for i, _ in ix.search(q["q"], k=len(ids), mode=m)].index(q["gold"]) + 1 for q in ins])
        ret[m] = {"hit@1": round(float((r <= 1).mean()), 3), "hit@3": round(float((r <= 3).mean()), 3), "MRR": round(float((1 / r).mean()), 3)}
    thr1 = json.load(open("models/config.json"))["threshold"]
    gate = json.load(open("models/gate.json"))
    res = {"questions": {"answerable": len(ins), "not_in_documents": len(oos)}, "retrieval": ret, "versions": {}}
    for name, g, t_use in (("v1_threshold_as_shipped", None, thr1), ("v1_threshold_retuned_on_all_dev", None, gate["v1_retuned_threshold"]), ("v2_learned_gate", gate, thr1)):
        ans = cite = ref = 0; over = []; leaked = []; wrong = []
        for q in ins:
            r = answer(q["q"], ix, t_use, use_llm=False, gate=g)
            if r["status"].startswith("ANSWERED"):
                ans += 1
                if q["gold"] in [c["id"] for c in r["citations"]]:
                    cite += 1
                else:
                    wrong.append(q["q"])
            else:
                over.append(q["q"])
        for q in oos:
            r = answer(q["q"], ix, t_use, use_llm=False, gate=g)
            if r["status"] == "REFUSED":
                ref += 1
            else:
                leaked.append(q["q"])
        res["versions"][name] = {
            "answerable_answered": f"{ans}/{len(ins)}", "answerable_answered_95ci": wilson(ans, len(ins)),
            "answered_with_correct_citation": f"{cite}/{len(ins)}", "answered_with_correct_citation_95ci": wilson(cite, len(ins)),
            "not_in_documents_refused": f"{ref}/{len(oos)}", "not_in_documents_refused_95ci": wilson(ref, len(oos)),
            "over_refused": over, "wrongly_answered": leaked, "answered_but_wrong_citation": wrong}
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(f"{out}/metrics_final.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
