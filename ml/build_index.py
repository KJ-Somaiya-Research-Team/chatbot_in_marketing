"""Embed every passage and save the matrix. Usage: python ml/build_index.py <model> <output.npy>"""
import sys
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from rag.retriever import load_corpus  # noqa: E402


def main(model_name: str, output: str) -> None:
    chunks = load_corpus(ROOT / "data" / "corpus.jsonl")
    model = SentenceTransformer(model_name, device="cpu")
    start = time.perf_counter()
    embeddings = model.encode(
        [c.search_text for c in chunks], batch_size=64, normalize_embeddings=True, show_progress_bar=False
    )
    np.save(output, embeddings.astype(np.float32))
    print(f"{len(chunks)} passages embedded in {time.perf_counter() - start:.0f} s -> {output}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
