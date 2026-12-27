"""Fine-tune the embedding model on synthetic WixQA questions.

Each example is (question, passage that answers it, BM25 hard negative). The labels name
an article, so the positive is the passage in it that best matches the question and answer.
The loss also treats every other passage in the batch as a negative.
"""
import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.losses import MultipleNegativesRankingLoss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from rag.bm25 import BM25  # noqa: E402
from rag.retriever import QUERY_PREFIX, load_corpus  # noqa: E402

BASE_MODEL = "BAAI/bge-small-en-v1.5"
# The top few BM25 results are often near-duplicates that also answer the question.
NEGATIVE_RANKS = slice(3, 30)


def build_examples(seed: int) -> list[dict]:
    chunks = load_corpus(ROOT / "data" / "corpus.jsonl")
    texts = [c.search_text for c in chunks]
    bm25 = BM25(texts)
    by_article = defaultdict(list)
    for i, chunk in enumerate(chunks):
        by_article[chunk.article_id].append(i)

    rng = random.Random(seed)
    examples = []
    with (ROOT / "data" / "train.jsonl").open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            gold = by_article[row["article_ids"][0]]
            positive = gold[int(np.argmax(bm25.scores(f"{row['question']} {row['answer']}")[gold]))]
            scores = bm25.scores(row["question"])
            scores[gold] = -1
            negative = rng.choice(np.argsort(-scores)[NEGATIVE_RANKS].tolist())
            examples.append(
                {
                    "anchor": QUERY_PREFIX + row["question"],
                    "positive": texts[positive],
                    "negative": texts[negative],
                }
            )
    rng.shuffle(examples)
    return examples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "embedder"))
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    start = time.perf_counter()
    examples = build_examples(args.seed)
    print(f"{len(examples)} examples built in {time.perf_counter() - start:.0f} s", flush=True)

    model = SentenceTransformer(BASE_MODEL, device="cpu")
    full_length = model.max_seq_length
    model.max_seq_length = 256  # shorter passages keep CPU training practical
    trainer = SentenceTransformerTrainer(
        model=model,
        args=SentenceTransformerTrainingArguments(
            output_dir=str(ROOT / "artifacts" / "checkpoints"),
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            per_device_train_batch_size=args.batch_size,
            learning_rate=args.lr,
            warmup_steps=20,
            logging_steps=10,
            save_strategy="no",
            report_to="none",
            seed=args.seed,
            use_cpu=True,
            disable_tqdm=True,
        ),
        train_dataset=Dataset.from_list(examples),
        loss=MultipleNegativesRankingLoss(model),
    )
    start = time.perf_counter()
    trainer.train()
    print(f"trained {trainer.state.global_step} steps in {time.perf_counter() - start:.0f} s", flush=True)
    if args.max_steps < 0:
        model.max_seq_length = full_length
        model.save_pretrained(args.output)
        print(f"saved to {args.output}")


if __name__ == "__main__":
    main()
