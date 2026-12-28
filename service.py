import os
import threading
import time
from collections import Counter, deque
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=200)


def load():
    backend = os.getenv("ENGINE", "torch")
    if backend == "vllm":
        from engine import VllmRouter

        return VllmRouter()
    if backend != "torch":
        raise ValueError("unknown engine")
    from predict_v3 import GuardedRouter

    return GuardedRouter()


def create(factory=load):
    lock = threading.Lock()
    counts = Counter()
    times = deque(maxlen=512)

    @asynccontextmanager
    async def lifespan(app):
        app.state.router = factory()
        yield
        del app.state.router

    api = FastAPI(lifespan=lifespan)

    @api.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({"error": "invalid input"}, status_code=422)

    @api.get("/health")
    def health():
        return {"ready": hasattr(api.state, "router")}

    @api.get("/metrics")
    def metrics():
        with lock:
            n = len(times)
            return {
                "counts": dict(counts),
                "window": n,
                "p95_ms": sorted(times)[(95 * n - 1) // 100] if n else None,
            }

    @api.post("/route")
    def route(q: Query):
        start = time.perf_counter()
        with lock:
            try:
                label, why = api.state.router.route(q.text)
            except Exception:  # noqa: BLE001 - never echo customer input
                counts["errors"] += 1
                return JSONResponse(
                    {"label": "review", "reason": "unavailable"}, status_code=503
                )
            finally:
                times.append(round((time.perf_counter() - start) * 1000, 3))
            counts["ok"] += 1
            counts[label] += 1
            return {"label": label, "reason": why}

    return api


app = create()
