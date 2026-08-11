"""API route definitions for the HALO backend."""

from __future__ import annotations

import logging
import threading
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query

from halo.api.app import get_state
from halo.api.schemas import (
    AlertListResponse,
    DetectionAlert,
    FederationStatus,
    HealthResponse,
    RoundMetrics,
    SimulationStartResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Server health check."""
    return HealthResponse()


# ---------------------------------------------------------------------------
# Federation
# ---------------------------------------------------------------------------


@router.get("/federation/status", response_model=FederationStatus)
async def federation_status():
    """Current federated learning process status."""
    state = get_state()
    return state.federation_status


@router.get("/federation/rounds", response_model=list[RoundMetrics])
async def federation_rounds():
    """Historical per-round metrics."""
    state = get_state()
    return state.round_metrics


@router.post("/federation/start", response_model=SimulationStartResponse)
async def start_simulation():
    """Trigger a new FL simulation in the background.

    The simulation runs in a separate thread to avoid blocking the API.
    """
    state = get_state()

    if state.is_simulation_running:
        raise HTTPException(status_code=409, detail="Simulation already running.")

    def _run():
        try:
            state.is_simulation_running = True
            state.federation_status.is_running = True

            from halo.federated.server import run_simulation
            results = run_simulation()

            # Update state with results
            if results.get("round_metrics"):
                state.round_metrics = [
                    RoundMetrics(**rm) for rm in results["round_metrics"]
                ]
                state.federation_status.current_round = len(state.round_metrics)

        except Exception as e:
            logger.error("Simulation failed: %s", e, exc_info=True)
        finally:
            state.is_simulation_running = False
            state.federation_status.is_running = False

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    return SimulationStartResponse(
        message="FL simulation started in background.",
        status="running",
    )


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------


@router.get("/alerts", response_model=AlertListResponse)
async def list_alerts(
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    min_severity: Optional[float] = Query(None, ge=0.0, le=1.0),
):
    """Paginated list of detection alerts, sorted by severity (descending)."""
    state = get_state()
    alerts = state.alerts

    # Filter by minimum severity
    if min_severity is not None:
        alerts = [a for a in alerts if a.severity_score >= min_severity]

    # Sort by severity_score descending
    alerts = sorted(alerts, key=lambda a: a.severity_score, reverse=True)

    # Paginate
    total = len(alerts)
    start = (page - 1) * page_size
    end = start + page_size
    page_alerts = alerts[start:end]

    return AlertListResponse(
        alerts=page_alerts,
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/alerts/{alert_id}", response_model=DetectionAlert)
async def get_alert(alert_id: UUID):
    """Retrieve a single alert by ID, including its explanation."""
    state = get_state()
    for alert in state.alerts:
        if alert.alert_id == alert_id:
            return alert
    raise HTTPException(status_code=404, detail="Alert not found.")
