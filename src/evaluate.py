"""python -m src.evaluate     Retrieval quality (hit@k, MRR) for BM25 vs TF-IDF vs hybrid, and answer/refuse behaviour.
Questions alternate into DEV (choose the refusal threshold) and TEST (report numbers), so the threshold is never tuned on the test set."""
import json, os
import numpy as np
from .ingest import load_chunks
from .retrieve import Index
from .answer import answer


def main(docs="data/docs", qfile="eval/questions.json", out="reports"):
    os.makedirs(out, exist_ok=True); os.makedirs("models", exist_ok=True)
    ix = Index(load_chunks(docs))
    ids = [c["id"] for c in ix.chunks]
    Q = json.load(open(qfile, encoding="utf-8"))
    ins = [q for q in Q if q["gold"] and q["gold"] in ids]
    oos = [q for q in Q if not q["gold"]]
    dev = ins[0::2] + oos[0::2]; test = ins[1::2] + oos[1::2]
    skipped = [q["q"] for q in Q if q["gold"] and q["gold"] not in ids]

    def retrieval(qs, mode):
        r = []
        for q in qs:
            if not q["gold"]:
                continue
            order = [ids[i] for i, _ in ix.search(q["q"], k=len(ids), mode=mode)]
            r.append(order.index(q["gold"]) + 1)
        r = np.array(r)
        return {"n": int(len(r)), "hit@1": round(float((r <= 1).mean()), 3), "hit@3": round(float((r <= 3).mean()), 3),
                "hit@5": round(float((r <= 5).mean()), 3), "MRR": round(float((1 / r).mean()), 3)}

    ret = {m: retrieval(ins, m) for m in ("bm25", "tfidf", "hybrid")}  # nothing is tuned for retrieval, so all in-scope questions are used

    def ev(q):
        top = ix.search(q["q"], k=1)[0][0]
        return ix.evidence(q["q"], top)

    # choose threshold on DEV: maximise (answer-rate on in-scope + refuse-rate on out-of-scope) / 2
    grid = np.linspace(0.1, 0.9, 81)
    de = {id(q): ev(q) for q in dev}
    best = max(grid, key=lambda t: (np.mean([de[id(q)] >= t for q in dev if q["gold"]]) + np.mean([de[id(q)] < t for q in dev if not q["gold"]])) / 2)
    thr = float(best)

    ans_ok = cite_ok = ref_ok = 0; ni = no = 0; wrong_cites = []; leaked = []; over_refused = []
    for q in test:
        r = answer(q["q"], ix, thr, use_llm=False)
        if q["gold"]:
            ni += 1
            if r["status"].startswith("ANSWERED"):
                ans_ok += 1
                if q["gold"] in [c["id"] for c in r["citations"]]:
                    cite_ok += 1
                else:
                    wrong_cites.append(q["q"])
            else:
                over_refused.append(q["q"])
        else:
            no += 1
            if r["status"] == "REFUSED":
                ref_ok += 1
            else:
                leaked.append(q["q"])
    res = {"chunks": len(ids), "questions": {"in_scope": len(ins), "out_of_scope": len(oos), "dev": len(dev), "test": len(test)},
           "skipped_questions_gold_not_in_corpus": skipped,
           "retrieval_all_in_scope_questions": ret, "threshold_chosen_on_dev": round(thr, 3),
           "answer_behaviour_on_test": {
               "in_scope_answered": f"{ans_ok}/{ni}", "answered_with_gold_cited": f"{cite_ok}/{ni}",
               "out_of_scope_refused": f"{ref_ok}/{no}", "wrongly_answered_out_of_scope": leaked, "in_scope_but_refused": over_refused, "answered_but_gold_missing": wrong_cites}}
    json.dump(res, open(f"{out}/metrics.json", "w"), indent=2)
    json.dump({"threshold": thr}, open("models/config.json", "w"))

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    w = 0.25
    for j, m in enumerate(("bm25", "tfidf", "hybrid")):
        ax[0].bar(np.arange(4) + j * w, [ret[m][k] for k in ("hit@1", "hit@3", "hit@5", "MRR")], w, label=m)
    ax[0].set_xticks(np.arange(4) + w, ["hit@1", "hit@3", "hit@5", "MRR"]); ax[0].set_ylim(0, 1.05); ax[0].legend(); ax[0].set_title("Retrieval quality (all 32 in-scope questions)")
    a = [ev(q) for q in test if q["gold"]]; b = [ev(q) for q in test if not q["gold"]]
    ax[1].hist([a, b], bins=12, label=["in-scope", "out-of-scope"], color=["#0f9d8a", "#e5484d"]); ax[1].axvline(thr, color="k", ls="--", label=f"refuse below {thr:.2f}")
    ax[1].legend(); ax[1].set_title("Evidence score separates answerable from unanswerable"); ax[1].set_xlabel("evidence score")
    plt.tight_layout(); plt.savefig(f"{out}/report.png", dpi=130); plt.close()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
