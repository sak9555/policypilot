"""python -m src.train_gate   Train the refusal gate on the DEVELOPMENT questions only (eval/questions.json + eval/questions_heldout.json, which became development data once I had looked at its results).
The threshold is chosen from leave-one-out probabilities, so no question is scored by a model that saw it.
The final test file (eval/questions_final.json) is never read here."""
import json, os
import numpy as np
from .ingest import load_chunks
from .retrieve import Index
from . import gate as G


def main(docs="data/docs", qfiles=("eval/questions.json", "eval/questions_heldout.json"), out="models/gate.json", names=None):
    names = list(names or G.FEATURES)
    ix = Index(load_chunks(docs)); ids = {c["id"] for c in ix.chunks}
    Q = [q for f in qfiles for q in json.load(open(f, encoding="utf-8")) if (not q["gold"]) or q["gold"] in ids]
    X = np.array([G.features(q["q"], ix, names) for q in Q]); y = np.array([1 if q["gold"] else 0 for q in Q])
    loo = np.zeros(len(Q))
    for i in range(len(Q)):
        m = np.arange(len(Q)) != i
        loo[i] = G.prob(G.fit(X[m], y[m], names=names), X[i])
    def bal(p, t):
        return (np.mean(p[y == 1] >= t) + np.mean(p[y == 0] < t)) / 2
    grid = np.linspace(0.05, 0.95, 91)
    t = float(max(grid, key=lambda g: (bal(loo, g), -abs(g - 0.5))))
    model = G.fit(X, y, names=names)
    v1 = X[:, names.index("evidence_v1")]
    v1t = float(max(np.linspace(0.1, 0.9, 81), key=lambda g: bal(v1, g)))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"model": model, "threshold": t, "trained_on": f"{len(Q)} development questions: {list(qfiles)}", "leave_one_out_balanced_accuracy": round(float(bal(loo, t)), 3), "v1_retuned_threshold": v1t}, open(out, "w"), indent=1)
    print(f"development questions: {len(Q)} ({int(y.sum())} answerable, {int((1 - y).sum())} not)")
    print(f"learned gate, leave-one-out balanced accuracy: {bal(loo, t):.3f}  (threshold {t:.2f})")
    print(f"v1 single evidence score, best threshold {v1t:.2f}, in-sample balanced accuracy: {bal(v1, v1t):.3f}  (optimistic: threshold picked on the same questions)")
    print("weights:", {f: round(w, 2) for f, w in zip(names, model["coef"])})


if __name__ == "__main__":
    import sys
    if "--v3" in sys.argv:
        # v3: development data now also includes the v2 final set (it has been used once), and the gate gets two extra signals.
        # We also train the OLD 7 signals on the same bigger data, so any gain can be credited to the right cause.
        dev3 = ("eval/questions.json", "eval/questions_heldout.json", "eval/questions_final.json")
        main(qfiles=dev3, out="models/gate_v3.json", names=G.FEATURES_V3)
        main(qfiles=dev3, out="models/gate_v2_features_more_data.json", names=G.FEATURES)
    else:
        main()
