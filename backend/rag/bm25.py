"""BM25 with precomputed term weights in a sparse matrix."""
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75) -> None:
        self.vectorizer = CountVectorizer(stop_words="english", token_pattern=r"(?u)\b\w+\b")
        counts = self.vectorizer.fit_transform(texts).tocoo()
        n_docs = counts.shape[0]
        doc_len = np.bincount(counts.row, weights=counts.data, minlength=n_docs)
        doc_freq = np.bincount(counts.col, minlength=counts.shape[1])
        idf = np.log(1 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
        length_norm = k1 * (1 - b + b * doc_len / doc_len.mean())
        weights = idf[counts.col] * counts.data * (k1 + 1) / (counts.data + length_norm[counts.row])
        self.weights = sparse.csc_matrix((weights, (counts.row, counts.col)), shape=counts.shape)

    def scores(self, query: str) -> np.ndarray:
        terms = self.vectorizer.transform([query]).indices
        return np.asarray(self.weights[:, terms].sum(axis=1)).ravel()
