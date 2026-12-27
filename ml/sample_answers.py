"""Answer 30 random expert questions through the running API and save them for checking by hand.

Start the backend first. Fill in the last two columns of results/answers_to_check.csv yourself.
"""
import csv
import json
import random
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    with (ROOT / "data" / "test.jsonl").open(encoding="utf-8") as f:
        questions = random.Random(7).sample([json.loads(line) for line in f], 30)
    output = ROOT / "results" / "answers_to_check.csv"
    with output.open("w", newline="", encoding="utf-8-sig") as f, httpx.Client(timeout=60) as client:
        writer = csv.writer(f)
        writer.writerow(
            ["question", "expert_answer", "declined", "answer", "cited_sources", "supported (y/n)", "notes"]
        )
        for q in questions:
            response = client.post("http://localhost:8080/api/chat", json={"question": q["question"]})
            response.raise_for_status()
            body = response.json()
            cited = "\n\n".join(
                f"[{s['number']}] {s['title']} {s['url']}\n{s['text']}" for s in body["sources"] if s["cited"]
            )
            writer.writerow([q["question"], q["answer"], body["declined"], body["answer"], cited, "", ""])
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
