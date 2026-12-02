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
