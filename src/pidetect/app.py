"""Web page and JSON API. Submitted text is scored in memory and never stored or logged."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from .model import MAX_CHARS, Detector

WEB = Path(__file__).parent / "web"
MAX_BODY = MAX_CHARS * 12 + 1_000  # room for escaped characters
HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


class ScanRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHARS)


def create_app(detector: Detector | None = None) -> FastAPI:
    det = detector or Detector.load()
    app = FastAPI(title="Prompt injection detector", docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method == "POST":
            length = request.headers.get("content-length", "")
            if not length.isdigit():
                response = JSONResponse({"detail": "Content-Length is required"}, 411)
            elif int(length) > MAX_BODY:
                response = JSONResponse({"detail": "Request is too large"}, 413)
            else:
                response = await call_next(request)
        else:
            response = await call_next(request)
        response.headers.update(HEADERS)
        return response

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "threshold": det.threshold}

    @app.post("/api/scan")
    def scan(body: ScanRequest) -> dict:
        return asdict(det.scan(body.text))

    def page(name: str):
        return lambda: FileResponse(WEB / name)

    app.get("/", include_in_schema=False)(page("index.html"))
    app.get("/app.js", include_in_schema=False)(page("app.js"))
    app.get("/style.css", include_in_schema=False)(page("style.css"))
    return app
