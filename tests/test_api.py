"""Integration tests for the HALO FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient

from halo.api.app import create_app, get_state
from halo.api.schemas import DetectionAlert, TopFeature


@pytest.fixture
def client():
    """Create a test client with a fresh app state."""
    app = create_app()
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def reset_state():
    """Reset global state before each test."""
    state = get_state()
    state.alerts.clear()
    state.round_metrics.clear()
    state.is_simulation_running = False
    yield


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class TestHealth:
    def test_health_endpoint(self, client):
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data


# ---------------------------------------------------------------------------
# Federation
# ---------------------------------------------------------------------------


class TestFederation:
    def test_federation_status(self, client):
        response = client.get("/api/v1/federation/status")
        assert response.status_code == 200
        data = response.json()
        assert data["raw_data_exchanged"] is False
        assert "num_clients" in data

    def test_federation_rounds_empty(self, client):
        response = client.get("/api/v1/federation/rounds")
        assert response.status_code == 200
        assert response.json() == []


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------


class TestAlerts:
    def _seed_alerts(self):
        """Add test alerts to the global state."""
        state = get_state()
        state.alerts = [
            DetectionAlert(
                severity_score=0.95,
                severity="CRITICAL",
                predicted_class="DDoS",
                shap_summary="Flagged due to high outbound volume.",
                top_features=[
                    TopFeature(
                        feature_index=0,
                        feature_name="Flow Bytes/s",
                        attribution=0.45,
                    ),
                ],
            ),
            DetectionAlert(
                severity_score=0.60,
                severity="MEDIUM",
                predicted_class="PortScan",
                shap_summary="Unusual destination port distribution.",
            ),
            DetectionAlert(
                severity_score=0.30,
                severity="LOW",
                predicted_class="BENIGN",
                shap_summary="Normal traffic pattern.",
            ),
        ]

    def test_list_alerts(self, client):
        self._seed_alerts()
        response = client.get("/api/v1/alerts")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 3
        # Should be sorted by severity (descending)
        scores = [a["severity_score"] for a in data["alerts"]]
        assert scores == sorted(scores, reverse=True)

    def test_list_alerts_pagination(self, client):
        self._seed_alerts()
        response = client.get("/api/v1/alerts", params={"page_size": 2, "page": 1})
        data = response.json()
        assert len(data["alerts"]) == 2
        assert data["total"] == 3

    def test_list_alerts_severity_filter(self, client):
        self._seed_alerts()
        response = client.get("/api/v1/alerts", params={"min_severity": 0.9})
        data = response.json()
        assert data["total"] == 1
        assert data["alerts"][0]["severity"] == "CRITICAL"

    def test_get_alert_by_id(self, client):
        self._seed_alerts()
        state = get_state()
        alert_id = str(state.alerts[0].alert_id)

        response = client.get(f"/api/v1/alerts/{alert_id}")
        assert response.status_code == 200
        data = response.json()
        assert data["alert_id"] == alert_id
        assert data["shap_summary"] == "Flagged due to high outbound volume."

    def test_get_alert_not_found(self, client):
        response = client.get("/api/v1/alerts/00000000-0000-0000-0000-000000000000")
        assert response.status_code == 404

    def test_empty_alerts(self, client):
        response = client.get("/api/v1/alerts")
        data = response.json()
        assert data["total"] == 0
        assert data["alerts"] == []
