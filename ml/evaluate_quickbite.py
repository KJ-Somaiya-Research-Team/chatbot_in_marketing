"""Small check of the QuickBite chatbot's search, using the exported model the site runs.

The filter cut-off is chosen on the tune questions and reported on the test questions.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))
from rag.onnx_embedder import OnnxEmbedder  # noqa: E402
from rag.policies import load_policies  # noqa: E402
from rag.retriever import Retriever  # noqa: E402


def main() -> None:
    questions = json.loads((ROOT / "ml" / "quickbite_questions.json").read_text(encoding="utf-8"))
    chunks = load_policies(BACKEND / "quickbite" / "policies.md")
    embedder = OnnxEmbedder(BACKEND / "model")
    retriever = Retriever(chunks, embedder, embedder.encode([c.search_text for c in chunks]))

    def top(question: str):
        return retriever.search(question, "dense", k=3)

    # Loose on purpose: refusing a real question is worse than passing an odd one to Gemini.
    lowest_covered = min(top(q)[0].score for q, _ in questions["tune"]["covered"])
    threshold = round(lowest_covered - 0.02, 3)
    (BACKEND / "quickbite" / "settings.json").write_text(json.dumps({"mode": "dense", "threshold": threshold}) + "\n")

    test = questions["test"]
    results = [(q, gold, top(q)) for q, gold in test["covered"]]
    report = {
        "articles": len(chunks),
        "threshold": threshold,
        "covered_questions": len(results),
        "correct_article_first": sum(hits[0].article_id == gold for _, gold, hits in results),
        "correct_article_in_top_3": sum(gold in [h.article_id for h in hits] for _, gold, hits in results),
        "covered_wrongly_refused": sum(hits[0].score < threshold for _, _, hits in results),
        "uncovered_questions": len(test["uncovered"]),
        "uncovered_refused_by_filter": sum(top(q)[0].score < threshold for q in test["uncovered"]),
    }
    (ROOT / "results" / "quickbite.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    for q, gold, hits in results:
        if hits[0].article_id != gold:
            print(f"MISS {q!r}: wanted {gold!r}, got {hits[0].article_id!r}")


if __name__ == "__main__":
    main()
