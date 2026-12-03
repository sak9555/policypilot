"""Conversation memory. A follow-up such as "Where will I see it?" has no topic of its own, so we resolve it with the previous question:
retrieval blends in the previous question (at lower weight) and the refusal gate judges the combined text.
A new, self-contained question is NOT mixed with the old one, so switching topic or asking something absent still works."""
import re
from .text import terms
from .answer import answer

FOLLOW = re.compile(r"^(and|also|then|what about|how about|what if|but)\b", re.I)
PRONOUN = re.compile(r"\b(it|its|they|them|their|that|those|this|these|there|one|ones)\b", re.I)


def is_followup(q, prev, vocab=None):
    """vocab: the words the documents contain. A short question made only of words the documents have never seen
    ("What is the speed of light?") is a new, off-topic question, not a follow-up, so it must not borrow the previous topic."""
    if not prev:
        return False
    qt = terms(q)
    cue = bool(FOLLOW.match(q.strip())) or (len(qt) <= 5 and bool(PRONOUN.search(q)))
    if vocab is not None and qt and not any(t in vocab for t in qt) and not cue:
        return False
    return len(qt) <= 2 or cue


class Session:
    def __init__(self, index, threshold, gate=None, memory=True, use_llm=False):
        self.index, self.threshold, self.gate, self.memory, self.use_llm = index, threshold, gate, memory, use_llm
        self.prev = None          # the last question that was answered (not refused)
        self.turns = []

    def ask(self, q):
        q = " ".join(str(q).split())
        ctx = self.prev if self.memory and is_followup(q, self.prev, self.index.idf) else None
        r = answer(q, self.index, self.threshold, use_llm=self.use_llm, gate=self.gate, context=ctx)
        r["used_context"] = ctx
        if r["status"].startswith("ANSWERED"):
            self.prev = (ctx + " " + q) if ctx and len(terms(q)) <= 2 else q
        self.turns.append((q, r["status"]))
        return r
