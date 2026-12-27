"""Download WixQA, check for question overlap between splits, and save JSONL files.

Synthetic questions that also appear in the simulated or expert sets are dropped
from training so the evaluation questions stay unseen.
"""
import json
import re
from pathlib import Path

from datasets import load_dataset

DATA = Path(__file__).resolve().parents[1] / "data"


def normalise(question: str) -> str:
    return " ".join(re.findall(r"\w+", question.lower()))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    DATA.mkdir(exist_ok=True)
    corpus = [dict(r) for r in load_dataset("Wix/WixQA", "wix_kb_corpus", split="train")]
    splits = {
        name: [dict(r) for r in load_dataset("Wix/WixQA", f"wixqa_{source}", split="train")]
        for name, source in [("train", "synthetic"), ("dev", "simulated"), ("test", "expertwritten")]
    }

    questions = {k: {normalise(r["question"]) for r in v} for k, v in splits.items()}
    known_ids = {a["id"] for a in corpus}
    report = {
        "articles": len(corpus),
        "questions": {k: len(v) for k, v in splits.items()},
        "overlap_train_dev": len(questions["train"] & questions["dev"]),
        "overlap_train_test": len(questions["train"] & questions["test"]),
        "overlap_dev_test": len(questions["dev"] & questions["test"]),
        "labels_missing_from_corpus": sum(
            i not in known_ids for rows in splits.values() for r in rows for i in r["article_ids"]
        ),
    }

    held_out = questions["dev"] | questions["test"]
    splits["train"] = [r for r in splits["train"] if normalise(r["question"]) not in held_out]
    # Tuning must not see test questions either.
    splits["dev"] = [r for r in splits["dev"] if normalise(r["question"]) not in questions["test"]]
    report["questions_after_dedup"] = {k: len(v) for k, v in splits.items()}

    write_jsonl(DATA / "corpus.jsonl", corpus)
    for name, rows in splits.items():
        write_jsonl(DATA / f"{name}.jsonl", rows)
    (DATA / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
