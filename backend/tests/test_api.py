import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main  # noqa: E402
from rag.answer import DECLINE_MESSAGE, GenerationError, cited_numbers  # noqa: E402
from rag.chunking import Chunk  # noqa: E402
from rag.retriever import Hit  # noqa: E402


class FakeRetriever:
    score = 5.0

    def search(self, question, mode, k):
        return [Hit("a", self.score, Chunk("a", "Refunds", "Steps", "https://example.com", "Open the order."))]


@pytest.fixture
def client(monkeypatch):
    retriever = FakeRetriever()
    monkeypatch.setattr(main, "load_retriever", lambda: (retriever, {"mode": "rerank", "threshold": 0.0}))
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    with TestClient(main.app) as c:
        c.retriever = retriever
        yield c


def reply_with(monkeypatch, result):
    async def fake(*_):
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(main, "generate", fake)


def ask(client, question="How do I refund?"):
    return client.post("/api/chat", json={"question": question})


def test_answer_marks_cited_sources(client, monkeypatch):
    reply_with(monkeypatch, "Open the order [1].")
    body = ask(client).json()
    assert body["declined"] is False
    assert body["sources"][0]["cited"] is True


def test_weak_evidence_declines_without_calling_the_model(client, monkeypatch):
    reply_with(monkeypatch, AssertionError("model should not be called"))
    client.retriever.score = -3.0
    body = ask(client).json()
    assert body["declined"] is True and body["answer"] == DECLINE_MESSAGE


@pytest.mark.parametrize("text", ["NO_ANSWER", "Just trust me.", "See [9]."])
def test_unsupported_answers_become_declines(client, monkeypatch, text):
    reply_with(monkeypatch, text)
    assert ask(client).json()["declined"] is True


def test_model_failure_is_an_error_status(client, monkeypatch):
    reply_with(monkeypatch, GenerationError("quota"))
    assert ask(client).status_code == 502


def test_missing_key_is_an_error_status(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    assert ask(client).status_code == 503


@pytest.mark.parametrize("question", ["", "   ", "x" * 1001])
def test_bad_questions_are_rejected(client, question):
    assert ask(client, question).status_code == 422


def test_citation_parsing():
    assert cited_numbers("A [2]. B [1, 2]. C [7].", 3) == [2, 1]
