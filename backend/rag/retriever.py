"""Hybrid retrieval: BM25 and dense search, reciprocal rank fusion, cross-encoder reranking.

Passages are searched, but articles are ranked, because the relevance labels are per article.
An article's score is the score of its best passage.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .chunking import Chunk, chunk_article

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from .onnx_embedder import OnnxEmbedder

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
RRF_K = 60
MODES = ("bm25", "dense", "hybrid", "rerank")


@dataclass
class Hit:
    article_id: str
    score: float
    chunk: Chunk


def load_corpus(path: Path) -> list[Chunk]:
    with Path(path).open(encoding="utf-8") as f:
        return [chunk for line in f for chunk in chunk_article(json.loads(line))]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda pair: -pair[1])


class Retriever:
    def __init__(
        self,
        chunks: list[Chunk],
        embedder: SentenceTransformer | OnnxEmbedder,
        embeddings: np.ndarray,
        reranker: CrossEncoder | None = None,
        candidates: int = 20,
        depth: int = 100,
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Index does not match the corpus. Rebuild it with ml/build_index.py")
        self.chunks = chunks
        self.embedder = embedder
        self.embeddings = embeddings
        self.reranker = reranker
        self.candidates = candidates
        self.depth = depth
        self.article_ids = list(dict.fromkeys(c.article_id for c in chunks))
        position = {a: i for i, a in enumerate(self.article_ids)}
        self.article_of = np.array([position[c.article_id] for c in chunks])

    @cached_property
    def bm25(self):
        # Loaded on first use because the web app runs dense search only and does not install scikit-learn.
        from .bm25 import BM25

        return BM25([c.search_text for c in self.chunks])

    def _rank_articles(self, scores: np.ndarray, excluded: np.ndarray | None) -> list[tuple[int, int]]:
        """Return (article, best chunk) pairs, best first."""
        if excluded is not None:
            scores = np.where(excluded, -np.inf, scores)
        best: dict[int, int] = {}
        for chunk in np.argsort(-scores, kind="stable"):
            if scores[chunk] == -np.inf:
                break
            best.setdefault(int(self.article_of[chunk]), int(chunk))
            if len(best) == self.depth:
                break
        return list(best.items())

    def search(self, question: str, mode: str = "rerank", k: int = 5, exclude: set[str] = frozenset()) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"Unknown mode: {mode}")
        excluded = np.array([c.article_id in exclude for c in self.chunks]) if exclude else None

        sparse_rank, dense_rank = [], []
        if mode != "dense":
            sparse_scores = self.bm25.scores(question)
            sparse_rank = self._rank_articles(sparse_scores, excluded)
        if mode != "bm25":
            query = self.embedder.encode(QUERY_PREFIX + question, normalize_embeddings=True)
            dense_scores = self.embeddings @ query
            dense_rank = self._rank_articles(dense_scores, excluded)

        if mode == "bm25":
            return [self._hit(a, sparse_scores[c], c) for a, c in sparse_rank[:k]]
        if mode == "dense":
            return [self._hit(a, dense_scores[c], c) for a, c in dense_rank[:k]]

        fused = reciprocal_rank_fusion([[a for a, _ in sparse_rank], [a for a, _ in dense_rank]])
        sparse_best, dense_best = dict(sparse_rank), dict(dense_rank)
        if mode == "hybrid":
            return [self._hit(a, s, dense_best.get(a, sparse_best.get(a))) for a, s in fused[:k]]

        if self.reranker is None:
            raise ValueError("Rerank mode needs a reranker")
        pairs = [
            (a, c)
            for a, _ in fused[: self.candidates]
            for c in dict.fromkeys(best[a] for best in (dense_best, sparse_best) if a in best)
        ]
        scores = self.reranker.predict(
            [(question, self.chunks[c].search_text) for _, c in pairs], show_progress_bar=False
        )
        top: dict[int, Hit] = {}
        for i in np.argsort(-scores, kind="stable"):
            article, chunk = pairs[i]
            top.setdefault(article, self._hit(article, scores[i], chunk))
        return list(top.values())[:k]

    def _hit(self, article: int, score: float, chunk: int) -> Hit:
        return Hit(self.article_ids[article], float(score), self.chunks[chunk])
