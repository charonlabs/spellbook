"""SpellTrace web app: FastAPI over the consumer store + a static SPA."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .store import TraceStore

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


def create_app(
    store: TraceStore,
    *,
    poll_seconds: float = 1.0,
    prune_after_hours: float | None = 48.0,
    prune_every_seconds: float = 600.0,
) -> FastAPI:
    async def _ingest_loop() -> None:
        last_prune = 0.0
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.to_thread(store.ingest)
            now = loop.time()
            if prune_after_hours is not None and now - last_prune > prune_every_seconds:
                last_prune = now
                pruned = await asyncio.to_thread(
                    store.prune_pool, prune_after_hours * 3600.0
                )
                if pruned:
                    logger.info("spelltrace_ui.pruned rows=%s", pruned)
            await asyncio.sleep(poll_seconds)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        task = asyncio.create_task(_ingest_loop())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app = FastAPI(title="SpellTrace", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.middleware("http")
    async def _revalidate_assets(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        # No build step means no hashed filenames: without an explicit policy, browsers
        # heuristically cache app.js/app.css and keep running stale UI after an edit.
        # no-cache = always revalidate (cheap 304 via ETag when unchanged).
        response = await call_next(request)
        path = request.url.path
        if path == "/" or path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    def _found(fn: Any, *args: Any) -> Any:  # noqa: ANN401
        try:
            return fn(*args)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"not found: {exc}") from exc

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/status")
    async def status() -> dict[str, Any]:
        return await asyncio.to_thread(store.status)

    @app.get("/api/sessions")
    async def sessions() -> list[dict[str, Any]]:
        return await asyncio.to_thread(store.sessions)

    @app.get("/api/sessions/{session_id}/calls")
    async def calls(session_id: str, limit: int = 1000) -> list[dict[str, Any]]:
        return await asyncio.to_thread(store.calls, session_id, limit)

    @app.get("/api/calls/{call_id}")
    async def call(call_id: str) -> dict[str, Any]:
        return await asyncio.to_thread(_found, store.call, call_id)

    @app.get("/api/calls/{call_id}/diff")
    async def diff(call_id: str, against: str | None = None) -> dict[str, Any]:
        return await asyncio.to_thread(_found, store.diff, call_id, against)

    @app.get("/api/calls/{call_id}/full")
    async def full(call_id: str, q: str | None = None) -> dict[str, Any]:
        return await asyncio.to_thread(_found, store.full, call_id, q)

    @app.get("/api/calls/{call_id}/request")
    async def raw_request(call_id: str) -> JSONResponse:
        body = await asyncio.to_thread(_found, store.raw_request, call_id)
        return JSONResponse(
            body,
            headers={
                "Content-Disposition": f'attachment; filename="spelltrace-{call_id}.json"'
            },
        )

    @app.get("/api/message/{blob_hash}")
    async def message(blob_hash: str) -> dict[str, Any]:
        return await asyncio.to_thread(_found, store.message, blob_hash)

    @app.get("/api/blob/{blob_hash}")
    async def blob(blob_hash: str) -> Any:  # noqa: ANN401
        return await asyncio.to_thread(_found, store.blob, blob_hash)

    return app
