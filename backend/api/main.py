"""FastAPI application for the Syntera RAG API.

Provides /chat, /status, and /health endpoints backed by the
ApplicationContainer dependency injection container.
"""

from fastapi import FastAPI, Request
from api.router import api_router
from core.container import ApplicationContainer


def create_app() -> FastAPI:
    app = FastAPI(
        title="Syntera RAG API",
        version="2.0.0",
        description="Local-first RAG system with dense + sparse retrieval, RRF fusion, and cross-encoder reranking.",
    )

    # Initialize container and attach to app state
    container = ApplicationContainer()
    app.state.container = container

    app.include_router(api_router, prefix="/api/v1")

    @app.get("/health")
    async def health(request: Request):
        container = getattr(request.app.state, "container", None)
        if not container:
            return {"status": "OFFLINE"}
        try:
            container.get_intelligence()
            return {"status": "ONLINE"}
        except Exception:
            return {"status": "DEGRADED"}

    return app


app = create_app()
