"""Retrieval logic with fake models, so nothing is downloaded."""
import pytest

from app import rag, retrieval


def fake_vector(text: str) -> list[float]:
    words = text.lower()
    return [1.0 + words.count("slew"), 1.0 + words.count("noise"), 1.0 + words.count("temperature")]


@pytest.fixture(autouse=True)
def fake_models(monkeypatch):
    retrieval._index.cache_clear()
    monkeypatch.delenv("RETRIEVER", raising=False)
    monkeypatch.setattr(retrieval, "embed_passages", lambda texts: [fake_vector(t) for t in texts])
    monkeypatch.setattr(retrieval, "embed_query", fake_vector)
    monkeypatch.setattr(retrieval, "rerank_scores",
                        lambda q, texts: [float("Settling" in t) for t in texts])
    yield
    retrieval._index.cache_clear()


def chunk(name):
    return {"source": name}


def test_rrf_rewards_agreement():
    fused = retrieval.rrf([[chunk("a"), chunk("b")], [chunk("b"), chunk("c")]], 3)
    assert [c["source"] for c in fused] == ["b", "a", "c"]


@pytest.mark.parametrize("mode", retrieval.MODES)
def test_every_mode_returns_sections(mode):
    results = retrieval.search("what limits slew rate", 3, mode)
    assert len(results) == 3 and all(r["source"] and r["text"] for r in results)


def test_rerank_reorders():
    assert "Settling" in retrieval.search("settling time", 1, "rerank")[0]["text"]


def test_falls_back_to_bm25(monkeypatch):
    def broken(text):
        raise OSError("model download failed")
    monkeypatch.setattr(retrieval, "embed_query", broken)
    assert retrieval.search("slew rate", 3, "vector") == rag.search("slew rate", 3)


def test_default_is_bm25():
    assert retrieval.search("slew rate") == rag.search("slew rate")
