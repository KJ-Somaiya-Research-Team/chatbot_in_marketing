import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag.answer import DECLINE_MESSAGE, NO_ANSWER, GenerationError, build_prompt, cited_numbers, generate

BACKEND = Path(__file__).resolve().parent
ROOT = BACKEND.parent
load_dotenv(BACKEND / ".env")
logger = logging.getLogger("uvicorn.error")

GEMINI_MODEL = os.getenv("GEMINI_API_MODEL", "gemini-3.1-flash-lite")


def load_retriever():
    # Imported here so the API tests do not need to load the models.
    import numpy as np
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from rag.retriever import RERANKER, Retriever, load_corpus

    settings = json.loads((BACKEND / "rag" / "settings.json").read_text())
    tuned = settings["embedder"] == "tuned"
    embedder = str(ROOT / "artifacts" / "embedder") if tuned else "BAAI/bge-small-en-v1.5"
    retriever = Retriever(
        load_corpus(ROOT / "data" / "corpus.jsonl"),
        SentenceTransformer(embedder, device="cpu"),
        np.load(ROOT / "artifacts" / f"{settings['embedder']}.npy"),
        CrossEncoder(RERANKER, device="cpu") if settings["mode"] == "rerank" else None,
        candidates=settings["candidates"],
    )
    return retriever, settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.retriever, app.state.settings = await run_in_threadpool(load_retriever)
    async with httpx.AsyncClient(timeout=30.0) as client:
        app.state.http = client
        yield


app = FastAPI(title="Support RAG", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("FRONTEND_URL", "http://localhost:5173")],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000, pattern=r"\S")


class Source(BaseModel):
    number: int
    title: str
    heading: str
    url: str
    text: str
    score: float
    cited: bool


class ChatResponse(BaseModel):
    answer: str
    declined: bool
    sources: list[Source]


@app.get("/api/health")
async def health():
    return {"status": "ok", "generation": bool(os.getenv("GEMINI_API_KEY"))}


@app.post("/api/chat")
async def chat(body: ChatRequest, request: Request) -> ChatResponse:
    state = request.app.state
    question = body.question.strip()
    hits = await run_in_threadpool(state.retriever.search, question, state.settings["mode"], 5)

    def respond(answer: str, declined: bool, cited: list[int] = ()) -> ChatResponse:
        sources = [
            Source(
                number=i,
                title=h.chunk.title,
                heading=h.chunk.heading,
                url=h.chunk.url,
                text=h.chunk.text,
                score=round(h.score, 3),
                cited=i in cited,
            )
            for i, h in enumerate(hits, start=1)
        ]
        return ChatResponse(answer=answer, declined=declined, sources=sources)

    if not hits or hits[0].score < state.settings["threshold"]:
        return respond(DECLINE_MESSAGE, declined=True)

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(503, "GEMINI_API_KEY is not set, so answers cannot be generated.")
    try:
        answer = await generate(state.http, api_key, GEMINI_MODEL, build_prompt(question, hits))
    except GenerationError as e:
        logger.error("Generation failed: %s", e)
        raise HTTPException(502, "The language model is unavailable. Please try again.") from e

    cited = cited_numbers(answer, len(hits))
    # An answer that cites nothing cannot be checked, so it is treated as a decline.
    if NO_ANSWER in answer or not cited:
        return respond(DECLINE_MESSAGE, declined=True)
    return respond(answer, declined=False, cited=cited)
