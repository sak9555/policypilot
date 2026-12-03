"""python -m src.evaluate_v3   The ONE evaluation of version 3, on files written before any v3 code existed (see eval/FROZEN_v3.txt):
  eval/questions_v3.json  35 answerable, 10 banking-related but NOT in the documents, 5 off-topic
  eval/dialogues_v3.json  12 two-question conversations whose second question only makes sense with the first
Compares: retrieval modes, five refusal variants (v1, v1 re-tuned, v2 gate, v2 signals retrained on more data, v3 gate) and memory on/off."""
import json, math, os
import numpy as np
from .ingest import load_chunks
from .retrieve import Index
from .answer import answer
from .chat import Session


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - h) / d, 2), round((c + h) / d, 2)]


def main(docs="data/docs", out="reports"):
    ix = Index(load_chunks(docs)); ids = [c["id"] for c in ix.chunks]
    Q = json.load(open("eval/questions_v3.json", encoding="utf-8"))
    ins = [q for q in Q if q["gold"]]; oos = [q for q in Q if not q["gold"]]
    related, offtopic = oos[:10], oos[10:]
    res = {"questions": {"answerable": len(ins), "absent_but_banking_related": len(related), "off_topic": len(offtopic)}, "retrieval": {}, "variants": {}, "memory": {}}
    for m in ("bm25", "tfidf", "lsa", "hybrid", "hybrid3"):
        r = np.array([[ids[i] for i, _ in ix.search(q["q"], k=len(ids), mode=m)].index(q["gold"]) + 1 for q in ins])
        res["retrieval"][m] = {"hit@1": round(float((r <= 1).mean()), 3), "hit@3": round(float((r <= 3).mean()), 3), "MRR": round(float((1 / r).mean()), 3)}
    thr1 = json.load(open("models/config.json"))["threshold"]
    g2 = json.load(open("models/gate.json")); g2m = json.load(open("models/gate_v2_features_more_data.json")); g3 = json.load(open("models/gate_v3.json"))
    variants = [("v1: single threshold 0.42 (as shipped)", None, thr1), ("v1: threshold re-tuned on 144 dev questions", None, g3["v1_retuned_threshold"]),
                ("v2: learned gate (as shipped, 7 signals, 94 dev questions)", g2, thr1),
                ("v2 signals retrained on 144 dev questions", g2m, thr1), ("v3: learned gate (9 signals, 144 dev questions)", g3, thr1)]
    for name, g, t in variants:
        cite = ans = 0; over = []; leak_rel = []; leak_off = []; wrong_cite = []
        for q in ins:
            r = answer(q["q"], ix, t, use_llm=False, gate=g)
            if r["status"].startswith("ANSWERED"):
                ans += 1
                if q["gold"] in [c["id"] for c in r["citations"]]: cite += 1
                else: wrong_cite.append(q["q"])
            else: over.append(q["q"])
        for grp, leak in ((related, leak_rel), (offtopic, leak_off)):
            for q in grp:
                if answer(q["q"], ix, t, use_llm=False, gate=g)["status"] != "REFUSED": leak.append(q["q"])
        ok = cite + (len(related) - len(leak_rel)) + (len(offtopic) - len(leak_off))
        res["variants"][name] = {"answerable_answered_with_correct_citation": f"{cite}/{len(ins)}", "banking_related_absent_refused": f"{len(related) - len(leak_rel)}/{len(related)}",
                                 "off_topic_refused": f"{len(offtopic) - len(leak_off)}/{len(offtopic)}", "total_correct": f"{ok}/{len(Q)}", "total_correct_95ci": wilson(ok, len(Q)),
                                 "over_refused": over, "answered_but_absent": leak_rel + leak_off, "answered_with_wrong_citation": wrong_cite}
    D = json.load(open("eval/dialogues_v3.json", encoding="utf-8"))
    for label, mem in (("without memory", False), ("with memory", True)):
        h1 = h3 = cited = 0
        for d in D:
            s = Session(ix, thr1, gate=g2, memory=mem)
            s.ask(d["turn1"])
            from .chat import is_followup
            ctx = s.prev if (mem and is_followup(d["turn2"], s.prev, ix.idf)) else None
            rank = [ids[i] for i, _ in ix.search(d["turn2"], k=len(ids), context=ctx)]
            h1 += rank[0] == d["gold2"]; h3 += d["gold2"] in rank[:3]
            r = s.ask(d["turn2"])
            cited += r["status"].startswith("ANSWERED") and d["gold2"] in [c["id"] for c in r["citations"]]
        res["memory"][label] = {"second_question_hit@1": f"{h1}/{len(D)}", "hit@3": f"{h3}/{len(D)}", "answered_with_correct_citation": f"{cited}/{len(D)}"}
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(f"{out}/metrics_v3.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "variants"}, indent=2))
    for n, v in res["variants"].items():
        print(f"\n{n}\n  answerable cited {v['answerable_answered_with_correct_citation']} | related-absent refused {v['banking_related_absent_refused']} | off-topic refused {v['off_topic_refused']} | TOTAL {v['total_correct']} {v['total_correct_95ci']}")


if __name__ == "__main__":
    main()
