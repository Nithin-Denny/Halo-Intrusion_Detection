"""FastAPI application for the HALO IDS backend.

Provides REST endpoints for:
  - Federation status & control
  - Alert querying
  - Health checks
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from halo.api.schemas import (
    DetectionAlert,
    FederationStatus,
    RoundMetrics,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared application state
# ---------------------------------------------------------------------------


class AppState:
    """In-memory store for simulation results and alerts."""

    def __init__(self):
        self.federation_status = FederationStatus()
        self.round_metrics: List[RoundMetrics] = []
        self.alerts: List[DetectionAlert] = []
        self.is_simulation_running: bool = False


_state = AppState()


def get_state() -> AppState:
    """Return the global application state singleton."""
    return _state


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan — startup / shutdown hooks."""
    logger.info("HALO API starting up …")
    yield
    logger.info("HALO API shutting down …")


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="HALO — Federated Learning IDS",
        description=(
            "Privacy-preserving Intrusion Detection System API. "
            "Provides federation control, alert management, and "
            "explainability endpoints."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    # CORS — allow Streamlit dashboard to connect
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register routes
    from halo.api.routes import router
    app.include_router(router, prefix="/api/v1")

    return app


# Convenience: module-level app instance for ``uvicorn halo.api.app:app``
app = create_app()
