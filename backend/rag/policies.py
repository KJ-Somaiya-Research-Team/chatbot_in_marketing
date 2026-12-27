"""Loads the QuickBite help articles. Each is short enough to be a single passage."""
from pathlib import Path

from .chunking import Chunk


def load_policies(path: Path) -> list[Chunk]:
    articles = Path(path).read_text(encoding="utf-8").split("# ")[1:]
    chunks = []
    for article in articles:
        title, body = article.split("\n", 1)
        chunks.append(Chunk(title.strip(), title.strip(), "", "", body.strip()))
    return chunks
