"""Evaluate retrieval and declining.

python ml/evaluate.py dev    compare setups on the simulated set and save the chosen settings
python ml/evaluate.py test   report the expert set once, using the saved settings
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "ml")]
from metrics import bootstrap_ci, mrr_at_k, ndcg_at_k, recall_at_k  # noqa: E402
from rag.retriever import RERANKER, Retriever, load_corpus  # noqa: E402

RESULTS = ROOT / "results"
SETTINGS = ROOT / "backend" / "rag" / "settings.json"
CANDIDATE_COUNTS = (10, 20, 40)
METRICS = {
    "recall@5": lambda r, g: recall_at_k(r, g, 5),
    "mrr@10": lambda r, g: mrr_at_k(r, g, 10),
    "ndcg@10": lambda r, g: ndcg_at_k(r, g, 10),
}


def load_questions(split: str) -> list[dict]:
    with (ROOT / "data" / f"{split}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def run(retriever: Retriever, questions: list[dict], mode: str) -> tuple[dict, dict]:
    retriever.search("warm up", mode)
    per_question = {name: [] for name in METRICS}
    latency = []
    for q in questions:
        start = time.perf_counter()
        hits = retriever.search(q["question"], mode, k=10)
        latency.append((time.perf_counter() - start) * 1000)
        ranked, gold = [h.article_id for h in hits], set(q["article_ids"])
        for name, metric in METRICS.items():
            per_question[name].append(metric(ranked, gold))
    summary = {
        name: {"mean": round(float(np.mean(v)), 3), "ci95": [round(x, 3) for x in bootstrap_ci(v)]}
        for name, v in per_question.items()
    }
    summary["latency_ms"] = {f"p{p}": round(float(np.percentile(latency, p))) for p in (50, 95)}
    return summary, per_question


def evidence_scores(retriever: Retriever, questions: list[dict], mode: str) -> tuple[list[float], list[float]]:
    """Top score with the full corpus, and with the labelled articles removed."""
    covered = [retriever.search(q["question"], mode, k=1)[0].score for q in questions]
    removed = [
        retriever.search(q["question"], mode, k=1, exclude=set(q["article_ids"]))[0].score for q in questions
    ]
    return covered, removed


def decline_report(covered: list[float], removed: list[float], threshold: float) -> dict:
    labels = [1] * len(covered) + [0] * len(removed)
    return {
        "auroc": round(float(roc_auc_score(labels, covered + removed)), 3),
        "threshold": round(threshold, 4),
        "declined_when_articles_removed": round(float(np.mean(np.array(removed) < threshold)), 3),
        "declined_when_articles_present": round(float(np.mean(np.array(covered) < threshold)), 3),
    }


def off_topic_threshold(covered: list[float]) -> float:
    """Loose cut-off that wrongly declines about 5% of answerable questions.

    The score separates covered from uncovered questions poorly, so a stricter cut-off
    would refuse many questions the articles do answer.
    """
    return float(np.percentile(covered, 5))


def main(split: str) -> None:
    RESULTS.mkdir(exist_ok=True)
    questions = load_questions(split)
    chunks = load_corpus(ROOT / "data" / "corpus.jsonl")
    reranker = CrossEncoder(RERANKER, device="cpu")
    models = {"base": "BAAI/bge-small-en-v1.5", "tuned": str(ROOT / "artifacts" / "embedder")}
    retrievers = {
        name: Retriever(
            chunks,
            SentenceTransformer(path, device="cpu"),
            np.load(ROOT / "artifacts" / f"{name}.npy"),
            reranker,
        )
        for name, path in models.items()
    }

    runs = [("bm25", "tuned", "bm25", 20)]
    runs += [(f"{mode}_{name}", name, mode, 20) for mode in ("dense", "hybrid") for name in models]
    if split == "dev":
        runs += [(f"rerank_{name}_{n}", name, "rerank", n) for name in models for n in CANDIDATE_COUNTS]
    else:
        settings = json.loads(SETTINGS.read_text())
        n = settings["candidates"]
        runs += [(f"rerank_{name}_{n}", name, "rerank", n) for name in models]

    results, details = {}, {}
    for label, name, mode, candidates in runs:
        retrievers[name].candidates = candidates
        results[label], details[label] = run(retrievers[name], questions, mode)
        print(label, json.dumps(results[label]), flush=True)

    if split == "dev":
        label, name, mode, candidates = max(runs, key=lambda r: results[r[0]]["recall@5"]["mean"])
        settings = {"setup": label, "embedder": name, "mode": mode, "candidates": candidates}

    chosen = retrievers[settings["embedder"]]
    chosen.candidates = settings["candidates"]
    covered, removed = evidence_scores(chosen, questions, settings["mode"])
    if split == "dev":
        settings["threshold"] = round(off_topic_threshold(covered), 4)
        SETTINGS.write_text(json.dumps(settings, indent=2) + "\n")
    decline = decline_report(covered, removed, settings["threshold"])

    def difference(a: str, b: str) -> dict:
        gaps = {m: np.array(details[a][m]) - np.array(details[b][m]) for m in METRICS}
        return {
            m: {"mean": round(float(g.mean()), 3), "ci95": [round(x, 3) for x in bootstrap_ci(g)]}
            for m, g in gaps.items()
        }

    chosen_label = settings["setup"]
    pairs = [("dense_tuned", "dense_base")] + [(chosen_label, other) for other in results if other != chosen_label]
    comparisons = {f"{a} minus {b}": difference(a, b) for a, b in dict.fromkeys(pairs)}

    output = {
        "split": split,
        "questions": len(questions),
        "settings": settings,
        "retrieval": results,
        "paired_differences": comparisons,
        "decline": decline,
    }
    (RESULTS / f"{split}.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({k: output[k] for k in ("settings", "paired_differences", "decline")}, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("dev", "test"):
        sys.exit(__doc__)
    main(sys.argv[1])
