import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "ml")]

from metrics import bootstrap_ci, mrr_at_k, ndcg_at_k, recall_at_k  # noqa: E402
from rag.bm25 import BM25  # noqa: E402
from rag.chunking import Chunk, chunk_article, parse_sections, split_words  # noqa: E402
from rag.retriever import Retriever, reciprocal_rank_fusion  # noqa: E402


def test_sections_follow_headings_and_decode_entities():
    html = "<p>Intro &amp; notes</p><h2>Set <b>up</b></h2><ol><li>Click</li><li>Save</li></ol><script>x()</script>"
    assert parse_sections(html) == [("", "Intro & notes"), ("Set up", "Click\nSave")]


def test_split_keeps_every_word_and_respects_limit():
    text = "\n".join(["a b c", " ".join(f"w{i}" for i in range(25)), "d e"])
    pieces = split_words(text, max_words=10, overlap=3)
    assert all(len(p.split()) <= 10 for p in pieces)
    assert set(text.split()) == {w for p in pieces for w in p.split()}


def test_article_without_html_falls_back_to_contents():
    chunks = chunk_article({"id": "1", "title": "T", "url": "u", "html_content": "", "contents": "T\nBody text"})
    assert [c.text for c in chunks] == ["Body text"]
    assert chunks[0].search_text == "T\nBody text"


def test_bm25_prefers_matching_document():
    scores = BM25(["refund a payment", "add a gallery", "payment methods"]).scores("refund payment")
    assert scores.argmax() == 0 and scores[1] == 0


def test_bm25_handles_unknown_terms():
    assert not BM25(["refund a payment", "add a gallery"]).scores("zzz").any()


def test_fusion_rewards_agreement():
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 4, 1]], k=60)
    assert fused[0][0] == 2
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_metrics():
    ranked, relevant = ["a", "b", "c"], {"b", "z"}
    assert recall_at_k(ranked, relevant, 2) == 0.5
    assert mrr_at_k(ranked, relevant, 3) == 0.5
    assert ndcg_at_k(["b", "z"], relevant, 2) == pytest.approx(1.0)
    assert ndcg_at_k(["a"], relevant, 5) == 0
    low, high = bootstrap_ci([0, 1] * 50)
    assert low < 0.5 < high


class FakeEmbedder:
    def encode(self, text, **_):
        return np.array([1.0, 0.0])


class FakeReranker:
    def predict(self, pairs, **_):
        return np.array([5.0 if "gallery" in text else -5.0 for _, text in pairs])


@pytest.fixture
def retriever():
    chunks = [Chunk(i, t, "", "u", t) for i, t in [("p", "refund payment"), ("g", "gallery"), ("p", "other")]]
    embeddings = np.array([[0.9, 0.1], [0.5, 0.5], [0.1, 0.9]])
    return Retriever(chunks, FakeEmbedder(), embeddings, FakeReranker())


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_search_ranks_each_article_once(retriever, mode):
    ids = [h.article_id for h in retriever.search("refund payment", mode)]
    assert ids == ["p", "g"]


def test_reranker_can_reorder(retriever):
    assert retriever.search("refund payment", "rerank")[0].article_id == "g"


def test_excluded_articles_never_appear(retriever):
    for mode in ("bm25", "dense", "hybrid", "rerank"):
        assert [h.article_id for h in retriever.search("refund", mode, exclude={"p"})] == ["g"]


def test_mismatched_index_is_rejected():
    with pytest.raises(ValueError):
        Retriever([Chunk("a", "t", "", "u", "x")], FakeEmbedder(), np.zeros((2, 2)))
