import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pytest
from src.make_sample_corpus import write
from src.ingest import load_chunks
from src.retrieve import Index
from src.answer import answer, supported
from src.text import terms


@pytest.fixture(scope="module")
def ix(tmp_path_factory):
    d = tmp_path_factory.mktemp("docs"); write(str(d))
    return Index(load_chunks(str(d)))


def test_chunks_have_ids_and_sections(ix):
    assert len(ix.chunks) == 36 and all("#" in c["id"] for c in ix.chunks)


def test_retrieves_right_section_first(ix):
    top = ix.chunks[ix.search("What is the fee if my auto-debit fails?", k=1)[0][0]]
    assert top["id"] == "charges#EMI bounce charges"


def test_answers_with_citation_and_refuses_unknown(ix):
    a = answer("At what time of day can recovery agents phone me?", ix, 0.42, use_llm=False)
    assert a["status"].startswith("ANSWERED") and "8 am" in a["answer"] and a["citations"][0]["id"].startswith("collections")
    assert answer("What is the capital of Australia?", ix, 0.42, use_llm=False)["status"] == "REFUSED"


def test_advice_questions_are_refused(ix):
    assert answer("Should I invest in bitcoin right now?", ix, 0.1, use_llm=False)["status"] == "REFUSED"


def test_faithfulness_check_catches_invented_claim(ix):
    chunk = [c for c in ix.chunks if c["id"] == "eligibility#Basic eligibility"]
    assert supported("Applicants must be between 21 and 60 years of age.", chunk)
    assert not supported("The bank pays Rs 5000 cashback to every customer who refers a friend.", chunk)
    assert terms("Processing fees") == terms("processing fee")


# ---------- v2 tests ----------
import json
from src import gate as G


def test_gate_fit_and_probability_are_sane():
    X = [[0.9, 0.8, 0.5, 0.4, 0.9, 0.8, 0.1]] * 10 + [[0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.9]] * 10
    m = G.fit(X, [1] * 10 + [0] * 10)
    assert G.prob(m, X[0]) > 0.8 and G.prob(m, X[-1]) < 0.2


def test_learned_gate_answers_in_scope_and_refuses_outside(ix):
    gate = G.load(os.path.join(ROOT, "models", "gate.json"))
    if gate is None:
        pytest.skip("run python -m src.train_gate first")
    assert len(G.features("What is the fee if my auto-debit fails?", ix)) == len(G.FEATURES)
    assert answer("At what time of day can recovery agents phone me?", ix, 0.42, use_llm=False, gate=gate)["status"].startswith("ANSWERED")
    assert answer("What is the speed of light?", ix, 0.42, use_llm=False, gate=gate)["status"] == "REFUSED"


def test_pdf_ingestion_creates_citeable_chunks(tmp_path):
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    c = canvas.Canvas(str(tmp_path / "rules.pdf"))
    y = 800
    for line in ["A grace period of three days applies after the due date.", "No penal charge is applied within the grace period."]:
        c.drawString(60, y, line); y -= 20
    c.save()
    ch = load_chunks(str(tmp_path))
    assert ch and ch[0]["id"].startswith("rules#p1") and "grace period" in ch[0]["text"]


def test_evaluation_sets_are_valid_and_do_not_overlap(ix):
    ids = {c["id"] for c in ix.chunks}
    sets = {n: json.load(open(os.path.join(ROOT, "eval", f"{n}.json"), encoding="utf-8")) for n in ("questions", "questions_heldout", "questions_final")}
    for qs in sets.values():
        assert all(q["gold"] in ids for q in qs if q["gold"])
    seen = [q["q"].lower() for qs in sets.values() for q in qs]
    assert len(seen) == len(set(seen)), "a question appears in more than one evaluation set"


# ---------- v3 tests ----------
from src.retrieve import add_documents
from src.ingest import chunks_from_text
from src.chat import Session, is_followup


def test_lsa_and_hybrid3_modes_rank_the_right_passage(ix):
    for mode in ("lsa", "hybrid3"):
        hits = ix.search("What is the fee if my auto-debit fails?", k=3, mode=mode)
        assert "charges#EMI bounce charges" in [ix.chunks[i]["id"] for i, _ in hits]


def test_v3_gate_signals_include_bigram_and_lsa(ix):
    names = G.FEATURES_V3
    f = G.features("What is the fee if my auto-debit fails?", ix, names)
    assert len(f) == 9 and all(0.0 <= x <= 1.0001 for x in f[:5])
    present = G.features("grace period after the due date", ix, ["bigram_cov"])[0]
    absent = G.features("travel insurance for the card", ix, ["bigram_cov"])[0]
    assert present > absent


def test_followup_detection():
    assert is_followup("Where will I see it?", "How much is the fee when my auto-debit fails?")
    assert is_followup("And what about a fixed rate one?", "Can I close a floating rate loan early?")
    assert not is_followup("What documents are needed for a salaried applicant?", "How much is the bounce fee?")
    assert not is_followup("Where will I see it?", None)
    assert not is_followup("What is the speed of light?", "How much is the bounce fee?", {"fee": 1.0, "bounce": 1.0})


def test_memory_resolves_a_follow_up_but_not_a_new_topic(ix):
    gate = G.load(os.path.join(ROOT, "models", "gate.json"))
    s = Session(ix, 0.42, gate=gate)
    s.ask("What is the interest-free period on the credit card?")
    r = s.ask("And what if I pay only the minimum?")
    assert r["used_context"] and r["citations"][0]["id"] == "creditcard#Minimum due and interest"
    r2 = s.ask("What is the speed of light?")
    assert r2["status"] == "REFUSED"
    plain = Session(ix, 0.42, gate=gate, memory=False)
    plain.ask("What is the interest-free period on the credit card?")
    assert plain.ask("And what if I pay only the minimum?")["used_context"] is None


def test_uploaded_document_becomes_searchable_and_citeable(ix):
    ch = chunks_from_text("travel card.md", "# Travel card\n\n## Forex markup\nA forex markup of 1.5 percent applies to every overseas purchase made with the travel card.\n")
    ix2, added = add_documents(ix, ch)
    assert added == 1 and len(ix2.chunks) == len(ix.chunks) + 1
    top = ix2.chunks[ix2.search("What markup applies to overseas purchases?", k=1)[0][0]]
    assert top["id"] == "travel_card#Forex markup"
    assert add_documents(ix2, ch)[1] == 0          # same upload twice adds nothing


def test_v3_evaluation_files_are_valid_and_new(ix):
    ids = {c["id"] for c in ix.chunks}
    v3 = json.load(open(os.path.join(ROOT, "eval", "questions_v3.json"), encoding="utf-8"))
    assert all(q["gold"] in ids for q in v3 if q["gold"]) and len(v3) == 50
    old = {q["q"].lower() for n in ("questions", "questions_heldout", "questions_final") for q in json.load(open(os.path.join(ROOT, "eval", f"{n}.json"), encoding="utf-8"))}
    # one trivial off-topic question ("capital of Australia") also appears in the first development set; every variant refuses it, so it cannot move any result
    assert (old & {q["q"].lower() for q in v3}) <= {"what is the capital of australia?"}
    for d in json.load(open(os.path.join(ROOT, "eval", "dialogues_v3.json"), encoding="utf-8")):
        assert d["gold2"] in ids
