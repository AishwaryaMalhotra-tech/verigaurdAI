import json
from pathlib import Path

import pytest

import main
import wiki
from main import (
    CONTRADICTED, NOT_FOUND, SUPPORTED,
    build_premise, decide_label, risk_level, risk_score, split_sentences,
)

DATA = Path(__file__).parent / "data"


# ---- sentence splitting ----------------------------------------------------
def test_split_basic():
    assert split_sentences("One is here. Two is here! Is three here? Yes.") == [
        "One is here.", "Two is here!", "Is three here?", "Yes.",
    ]


def test_split_empty_and_whitespace():
    assert split_sentences("") == []
    assert split_sentences("   \n  ") == []


def test_split_keeps_decimals_together():
    assert split_sentences("Pi is about 3.14 in value. Next one.") == ["Pi is about 3.14 in value.", "Next one."]


# ---- label rules at the thresholds ----------------------------------------
def test_label_contradiction_threshold():
    assert decide_label(0.0, 0.50) == CONTRADICTED
    assert decide_label(0.0, 0.4999) == NOT_FOUND


def test_label_entailment_threshold():
    assert decide_label(0.70, 0.0) == SUPPORTED
    assert decide_label(0.6999, 0.0) == NOT_FOUND


def test_label_support_wins_over_contradiction():
    assert decide_label(0.9, 0.5) == SUPPORTED
    assert decide_label(0.1, 0.99) == CONTRADICTED


# ---- evidence passage (pronoun context) -----------------------------------
def test_build_premise_keeps_original_order_and_adds_lead_sentence():
    sents = ["Topic is X.", "It was made in 1990.", "Unrelated.", "He liked it."]
    # retrieved out of order: 3 then 1 -> joined in document order, lead sentence added in front
    assert build_premise(sents, [3, 1]) == "Topic is X. It was made in 1990. He liked it."


def test_build_premise_does_not_repeat_lead_sentence():
    sents = ["Topic is X.", "It was made in 1990.", "Unrelated."]
    assert build_premise(sents, [1, 0]) == "Topic is X. It was made in 1990."
    assert build_premise(sents, [1, 1]) == "Topic is X. It was made in 1990."


def test_build_premise_empty():
    assert build_premise([], []) == ""


# ---- risk ------------------------------------------------------------------
def test_risk_score_weights():
    assert risk_score([SUPPORTED, SUPPORTED]) == 0.0
    assert risk_score([CONTRADICTED, CONTRADICTED]) == 1.0
    assert risk_score([NOT_FOUND, SUPPORTED]) == 0.25
    assert risk_score([CONTRADICTED, NOT_FOUND, SUPPORTED, SUPPORTED]) == pytest.approx(0.375)
    assert risk_score([]) == 0.0


def test_risk_levels_at_boundaries():
    assert risk_level(0.0) == "LOW"
    assert risk_level(0.2999) == "LOW"
    assert risk_level(0.30) == "MEDIUM"
    assert risk_level(0.60) == "MEDIUM"
    assert risk_level(0.6001) == "HIGH"
    assert risk_level(1.0) == "HIGH"


# ---- endpoint (needs the real models; skipped, not faked, if unavailable) --
@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    with TestClient(main.app) as c:
        if main.state["checker"] is None:
            pytest.skip(f"Models not loaded, endpoint tests skipped: {main.state['error']}")
        yield c


def _passages():
    return json.loads((DATA / "sample_data.json").read_text(encoding="utf-8"))["passages"]


def test_health_and_samples(client):
    assert client.get("/health").json()["models_loaded"] is True
    assert len(client.get("/samples").json()["passages"]) == 5


@pytest.mark.parametrize("p", _passages(), ids=lambda p: p["id"])
def test_correct_sample_is_low(client, p):
    r = client.post("/check", json={"reference": p["reference"], "answer": p["correct_answer"]})
    assert r.status_code == 200
    assert r.json()["risk_level"] == "LOW", r.json()


@pytest.mark.parametrize("p", _passages(), ids=lambda p: p["id"])
def test_hallucinated_sample_is_medium_or_high(client, p):
    r = client.post("/check", json={"reference": p["reference"], "answer": p["hallucinated_answer"]})
    assert r.status_code == 200
    assert r.json()["risk_level"] in ("MEDIUM", "HIGH"), r.json()


def test_empty_answer_is_400(client):
    r = client.post("/check", json={"reference": "A fact here.", "answer": "  "})
    assert r.status_code == 400


def test_check_returns_503_when_models_missing(monkeypatch):
    from fastapi.testclient import TestClient

    saved = dict(main.state)  # the shared client's loaded models; put them back afterwards
    monkeypatch.setattr(main, "Checker", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    try:
        with TestClient(main.app) as c:
            r = c.post("/check", json={"reference": "A.", "answer": "B."})
            assert r.status_code == 503
            assert "boom" in r.json()["detail"]
    finally:
        main.state.update(saved)


# ---- Wikipedia (no-reference) mode ------------------------------------------
FAKE_WIKI_JSON = {"query": {"pages": {
    "2": {"title": "Second hit", "index": 2, "extract": "Second text."},
    "1": {"title": "Eiffel Tower", "index": 1, "extract": "The Eiffel Tower is in Paris."},
    "3": {"title": "Empty hit", "index": 3, "extract": "   "},
}}}


def test_wiki_parse_pages_orders_by_rank_and_drops_empty():
    pages = wiki.parse_pages(FAKE_WIKI_JSON)
    assert [p["title"] for p in pages] == ["Eiffel Tower", "Second hit"]
    assert pages[0]["url"] == "https://en.wikipedia.org/wiki/Eiffel_Tower"


def test_wiki_parse_pages_handles_no_results():
    assert wiki.parse_pages({}) == []
    assert wiki.parse_pages({"query": {}}) == []


def test_wiki_fetch_reference_caps_length_and_lists_sources(monkeypatch):
    big = {"query": {"pages": {"1": {"title": "A", "index": 1, "extract": "x" * 10000}}}}
    monkeypatch.setattr(wiki, "_search", lambda q: big)
    ref = wiki.fetch_reference("anything")
    assert len(ref["text"]) == wiki.MAX_CHARS
    assert ref["sources"] == [{"title": "A", "url": "https://en.wikipedia.org/wiki/A"}]


def test_check_auto_returns_sources_and_mode(client, monkeypatch):
    monkeypatch.setattr(wiki, "fetch_reference", lambda claim: {
        "text": "The Eiffel Tower is a wrought-iron tower in Paris. Construction finished in 1889.",
        "sources": [{"title": "Eiffel Tower", "url": "https://en.wikipedia.org/wiki/Eiffel_Tower"}],
    })
    r = client.post("/check_auto", json={"answer": "The Eiffel Tower is in Paris."})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "wikipedia"
    assert body["claims"][0]["sources"][0]["title"] == "Eiffel Tower"
    assert body["claims"][0]["label"] in ("SUPPORTED", "CONTRADICTED", "NOT FOUND")


def test_check_auto_no_wikipedia_hit_is_not_found(client, monkeypatch):
    monkeypatch.setattr(wiki, "fetch_reference", lambda claim: {"text": "", "sources": []})
    r = client.post("/check_auto", json={"answer": "Qwzx plorbs the fnord."})
    assert r.status_code == 200
    assert r.json()["claims"][0]["label"] == "NOT FOUND"


def test_check_auto_502_when_wikipedia_unreachable(client, monkeypatch):
    def boom(claim):
        raise wiki.WikiError("no internet")
    monkeypatch.setattr(wiki, "fetch_reference", boom)
    r = client.post("/check_auto", json={"answer": "The Eiffel Tower is in Paris."})
    assert r.status_code == 502
    assert "no internet" in r.json()["detail"]


def test_check_auto_empty_answer_is_400(client):
    assert client.post("/check_auto", json={"answer": "  "}).status_code == 400


def test_resolve_pronoun_uses_subject_of_first_sentence():
    topic = "The Eiffel Tower is in Paris."
    assert wiki.resolve_pronoun("It was designed by Leonardo da Vinci.", topic) == \
        "The Eiffel Tower was designed by Leonardo da Vinci."
    assert wiki.resolve_pronoun("Its height is 330 metres.", topic) == \
        "The Eiffel Tower's height is 330 metres."


def test_resolve_pronoun_leaves_other_claims_alone():
    topic = "The Eiffel Tower is in Paris."
    assert wiki.resolve_pronoun("Gustave Eiffel was an engineer.", topic) == "Gustave Eiffel was an engineer."
    assert wiki.resolve_pronoun(topic, topic) == topic
    assert wiki.resolve_pronoun("It is tall.", "Hmm.") == "It is tall."  # no subject found
