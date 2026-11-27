"""HTTP API + web UI.

  GET  /                 web UI (static/index.html)
  POST /api/ask          {"question": "..."} -> cited answer   (calls Claude: costs money)
  GET  /api/search?q=..  retrieval only, no LLM                (free)
  GET  /health

A public demo that calls a paid API needs a spending guard, so /api/ask has:
  - a per-IP limit (ASK_PER_IP_PER_HOUR, default 10)
  - a global daily cap (ASK_DAILY_LIMIT, default 150; ≈ $5/day at ~$0.03/answer)
  - an in-memory answer cache: repeated questions are free and don't count
Limits are in memory, which is correct for a single instance (the deployment).

Run: uv run uvicorn mevzuat_rag.api:app --reload
"""

import os
import time
from collections import OrderedDict, defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import date
from pathlib import Path
from threading import Lock

import anthropic
import psycopg
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from mevzuat_rag import rewrite
from mevzuat_rag.answer import answer
from mevzuat_rag.db import connect
from mevzuat_rag.embed import embed_query
from mevzuat_rag.llm import RefusedError
from mevzuat_rag.search import vector_search

STATIC = Path(__file__).parent / "static"
PER_IP_PER_HOUR = int(os.environ.get("ASK_PER_IP_PER_HOUR", "10"))
DAILY_LIMIT = int(os.environ.get("ASK_DAILY_LIMIT", "150"))
CACHE_SIZE = 256


@asynccontextmanager
async def lifespan(_: FastAPI):
    rewrite.DISK_CACHE = False
    embed_query("ısınma")  # load bge-m3 now, not on the first user's request
    yield


app = FastAPI(title="mevzuat-rag", lifespan=lifespan)


@app.exception_handler(psycopg.OperationalError)
def db_unavailable(_: Request, exc: psycopg.OperationalError) -> JSONResponse:
    print(f"database unavailable: {exc}")  # full detail in the logs, not to the user
    return JSONResponse({"detail": "Veritabanına şu an ulaşılamıyor."}, status_code=503)


# --- spending guard ------------------------------------------------------------------


class Limiter:
    def __init__(self) -> None:
        self.lock = Lock()
        self.by_ip: dict[str, deque[float]] = defaultdict(deque)
        self.day = date.today()
        self.today = 0

    def check(self, ip: str) -> None:
        now = time.time()
        with self.lock:
            if date.today() != self.day:
                self.day, self.today = date.today(), 0
            if self.today >= DAILY_LIMIT:
                raise HTTPException(429, "Günlük soru limiti doldu. Yarın tekrar deneyin.")
            hits = self.by_ip[ip]
            while hits and now - hits[0] > 3600:
                hits.popleft()
            if len(hits) >= PER_IP_PER_HOUR:
                raise HTTPException(429, f"Saatte en fazla {PER_IP_PER_HOUR} soru sorulabilir.")
            hits.append(now)
            self.today += 1


limiter = Limiter()
answer_cache: OrderedDict[str, dict] = OrderedDict()
cache_lock = Lock()


def client_ip(request: Request) -> str:
    # Behind Railway's proxy the client address is the first X-Forwarded-For entry.
    fwd = request.headers.get("x-forwarded-for")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "?")


def cache_key(question: str) -> str:
    return " ".join(question.replace("I", "ı").replace("İ", "i").lower().split()).rstrip("?. ")


# --- endpoints -----------------------------------------------------------------------


class AskRequest(BaseModel):
    question: str = Field(min_length=5, max_length=300)


@app.post("/api/ask")
def ask(body: AskRequest, request: Request) -> dict:
    key = cache_key(body.question)
    with cache_lock:
        if key in answer_cache:
            answer_cache.move_to_end(key)
            return {**answer_cache[key], "cached": True}

    limiter.check(client_ip(request))
    try:
        a = answer(body.question.strip())
    except RefusedError:
        raise HTTPException(422, "Bu soru yanıtlanamadı.")
    except anthropic.APIError:
        raise HTTPException(502, "Dil modeline şu an ulaşılamıyor, biraz sonra tekrar deneyin.")

    result = {
        "question": a.question,
        "answer": a.text,
        "not_found": a.not_found,
        "citations": [asdict(c) for c in a.citations],
        "sources": [{"citation": h.citation, "title": h.title, "url": h.url} for h in a.sources],
    }
    with cache_lock:
        answer_cache[key] = result
        if len(answer_cache) > CACHE_SIZE:
            answer_cache.popitem(last=False)
    return {**result, "cached": False}


@app.get("/api/search")
def search(q: str, k: int = 5) -> list[dict]:
    if not 2 <= len(q) <= 300:
        raise HTTPException(422, "q must be 2-300 characters")
    hits = vector_search(q, min(max(k, 1), 20))
    return [{"citation": h.citation, "title": h.title, "score": round(h.score, 3), "url": h.url,
             "text": h.text} for h in hits]


@app.get("/health")
def health() -> dict:
    # Checks the dependency that actually failed in testing: the database.
    with connect() as conn:
        conn.execute("SELECT 1")
    return {"ok": True}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")
