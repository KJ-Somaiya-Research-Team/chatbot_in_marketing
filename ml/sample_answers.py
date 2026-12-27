"""Ask the running chatbot the 36 QuickBite test questions and save the answers for checking by hand.

Start the backend first. Fill in the last two columns of results/answers_to_check.csv yourself.
"""
import csv
import json
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    test = json.loads((ROOT / "ml" / "quickbite_questions.json").read_text(encoding="utf-8"))["test"]
    questions = [(q, gold) for q, gold in test["covered"]] + [(q, "none, should decline") for q in test["uncovered"]]
    output = ROOT / "results" / "answers_to_check.csv"
    with output.open("w", newline="", encoding="utf-8-sig") as f, httpx.Client(timeout=60) as client:
        writer = csv.writer(f)
        writer.writerow(
            ["question", "expected_article", "declined", "answer", "cited_sources", "supported (y/n)", "notes"]
        )
        for question, expected in questions:
            response = client.post("http://localhost:8080/api/chat", json={"question": question})
            response.raise_for_status()
            body = response.json()
            cited = "\n\n".join(
                f"[{s['number']}] {s['title']}\n{s['text']}" for s in body["sources"] if s["cited"]
            )
            writer.writerow([question, expected, body["declined"], body["answer"], cited, "", ""])
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
