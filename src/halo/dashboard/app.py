"""HALO Streamlit Dashboard — real-time IDS monitoring interface.

Three main panels:
  1. Global Threat Feed — live alert table sorted by severity
  2. Alert Detail View — expandable cards with explanations
  3. Federation Health Panel — sidebar with FL progress & metrics
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import streamlit as st
import requests
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_BASE = "http://localhost:8000/api/v1"
REFRESH_INTERVAL = 5  # seconds

# Severity colour mapping
SEVERITY_COLORS = {
    "CRITICAL": "#1a1a2e",
    "HIGH": "#e74c3c",
    "MEDIUM": "#f39c12",
    "LOW": "#2ecc71",
}

SEVERITY_BADGES = {
    "CRITICAL": "⚫ CRITICAL",
    "HIGH": "🔴 HIGH",
    "MEDIUM": "🟡 MEDIUM",
    "LOW": "🟢 LOW",
}


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------


def fetch_json(endpoint: str, params: dict | None = None) -> dict | list | None:
    """Fetch JSON from the FastAPI backend."""
    try:
        resp = requests.get(f"{API_BASE}/{endpoint}", params=params, timeout=5)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as e:
        return None


def post_json(endpoint: str) -> dict | None:
    """POST to the FastAPI backend."""
    try:
        resp = requests.post(f"{API_BASE}/{endpoint}", timeout=5)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        return None


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="HALO — Intrusion Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------

st.markdown("""
<style>
    /* Dark theme overrides */
    .stApp {
        background-color: #0a0a1a;
    }

    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        color: white;
    }

    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
    }

    .main-header p {
        margin: 0.3rem 0 0 0;
        opacity: 0.85;
        font-size: 0.95rem;
    }

    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #2a2a4a;
        border-radius: 10px;
        padding: 1.2rem;
        text-align: center;
    }

    .metric-card h3 {
        color: #8b8ba7;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 0.3rem;
    }

    .metric-card .value {
        color: #e0e0ff;
        font-size: 1.8rem;
        font-weight: 700;
    }

    .alert-card {
        background: #12122a;
        border-left: 4px solid;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }

    .severity-critical { border-color: #1a1a2e; }
    .severity-high { border-color: #e74c3c; }
    .severity-medium { border-color: #f39c12; }
    .severity-low { border-color: #2ecc71; }

    .privacy-badge {
        background: #0d3b0d;
        color: #4caf50;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        border: 1px solid #2e7d32;
    }

    .status-running {
        color: #4caf50;
        animation: pulse 2s infinite;
    }

    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown("""
<div class="main-header">
    <h1>🛡️ HALO — Intrusion Detection System</h1>
    <p>Privacy-preserving federated learning for collaborative threat detection</p>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar — Federation Health Panel
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## 🏥 Federation Health")

    fed_status = fetch_json("federation/status")

    if fed_status:
        # Status indicator
        if fed_status.get("is_running"):
            st.markdown('<span class="status-running">● Simulation Running</span>',
                        unsafe_allow_html=True)
        else:
            st.markdown("⏸️ Idle")

        st.markdown("---")

        # Progress
        current = fed_status.get("current_round", 0)
        total = fed_status.get("total_rounds", 20)
        st.progress(min(current / max(total, 1), 1.0),
                     text=f"Round {current} / {total}")

        # Metrics
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Clients", fed_status.get("num_clients", 0))
        with col2:
            st.metric("Active", fed_status.get("active_clients", 0))

        st.metric("Strategy", fed_status.get("strategy", "—").upper())

        # Pruning info
        if fed_status.get("pruning_enabled"):
            compression = fed_status.get("pruning_compression_pct", 0)
            st.metric("Model Compression", f"{compression:.1f}%")

        # Privacy guarantee
        st.markdown("---")
        st.markdown(
            '<span class="privacy-badge">🔒 ZERO raw data exchanged</span>',
            unsafe_allow_html=True,
        )
        st.caption("All training happens locally on each client's device. "
                    "Only model weight updates are shared.")

    else:
        st.warning("⚠️ Cannot connect to HALO API. "
                    "Start the backend: `uvicorn halo.api.app:app`")

    st.markdown("---")

    # Controls
    st.markdown("## ⚙️ Controls")
    if st.button("🚀 Start Simulation", use_container_width=True):
        result = post_json("federation/start")
        if result:
            st.success(result.get("message", "Started!"))
        else:
            st.error("Failed to start simulation.")

    if st.button("🔄 Refresh Data", use_container_width=True):
        st.rerun()


# ---------------------------------------------------------------------------
# Main content — Global Threat Feed
# ---------------------------------------------------------------------------

st.markdown("## 📡 Global Threat Feed")

alerts_data = fetch_json("alerts", {"page_size": 100})

if alerts_data and alerts_data.get("alerts"):
    alerts = alerts_data["alerts"]

    # Summary metrics
    total_alerts = alerts_data.get("total", 0)
    critical = sum(1 for a in alerts if a.get("severity") == "CRITICAL")
    high = sum(1 for a in alerts if a.get("severity") == "HIGH")
    medium = sum(1 for a in alerts if a.get("severity") == "MEDIUM")
    low = sum(1 for a in alerts if a.get("severity") == "LOW")

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <h3>Total Alerts</h3>
            <div class="value">{total_alerts}</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <h3>⚫ Critical</h3>
            <div class="value" style="color: #9b59b6">{critical}</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="metric-card">
            <h3>🔴 High</h3>
            <div class="value" style="color: #e74c3c">{high}</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class="metric-card">
            <h3>🟡 Medium</h3>
            <div class="value" style="color: #f39c12">{medium}</div>
        </div>
        """, unsafe_allow_html=True)
    with m5:
        st.markdown(f"""
        <div class="metric-card">
            <h3>🟢 Low</h3>
            <div class="value" style="color: #2ecc71">{low}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Alert list with expandable detail cards
    for alert in alerts:
        severity = alert.get("severity", "LOW")
        badge = SEVERITY_BADGES.get(severity, severity)
        score = alert.get("severity_score", 0)
        cls = alert.get("predicted_class", "Unknown")
        summary = alert.get("shap_summary", "No explanation available.")
        alert_id = alert.get("alert_id", "—")
        ts = alert.get("timestamp", "—")

        with st.expander(
            f"{badge}  |  Score: {score:.4f}  |  {cls}  |  {ts[:19]}",
            expanded=False,
        ):
            st.markdown(f"**📋 Explanation:**")
            st.info(summary)

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown(f"**Alert ID:** `{alert_id}`")
                st.markdown(f"**Predicted Class:** `{cls}`")
                if alert.get("source_ip"):
                    st.markdown(
                        f"**Source:** `{alert['source_ip']}:{alert.get('source_port', '?')}`"
                    )
                if alert.get("dest_ip"):
                    st.markdown(
                        f"**Dest:** `{alert['dest_ip']}:{alert.get('dest_port', '?')}`"
                    )

            with col_b:
                # Feature importance chart
                top_features = alert.get("top_features", [])
                if top_features:
                    feat_names = [f.get("feature_name", "?") for f in top_features]
                    feat_vals = [f.get("attribution", 0) for f in top_features]

                    fig = go.Figure(go.Bar(
                        x=feat_vals,
                        y=feat_names,
                        orientation="h",
                        marker_color="#667eea",
                    ))
                    fig.update_layout(
                        title="Top Contributing Features",
                        xaxis_title="Attribution Score",
                        yaxis_title="",
                        height=250,
                        margin=dict(l=10, r=10, t=40, b=30),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#e0e0ff"),
                    )
                    st.plotly_chart(fig, use_container_width=True)

else:
    st.markdown("""
    <div style="text-align: center; padding: 3rem; color: #8b8ba7;">
        <h3>🔍 No alerts detected</h3>
        <p>Run a federated learning simulation to start detecting threats.</p>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Federation Rounds Chart
# ---------------------------------------------------------------------------

st.markdown("---")
st.markdown("## 📊 Federation Training Progress")

rounds_data = fetch_json("federation/rounds")

if rounds_data and len(rounds_data) > 0:
    df_rounds = pd.DataFrame(rounds_data)

    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        if "global_accuracy" in df_rounds.columns:
            fig_acc = go.Figure()
            fig_acc.add_trace(go.Scatter(
                x=df_rounds["round"],
                y=df_rounds["global_accuracy"],
                mode="lines+markers",
                name="Accuracy",
                line=dict(color="#667eea", width=2),
                marker=dict(size=6),
            ))
            if "global_f1" in df_rounds.columns:
                fig_acc.add_trace(go.Scatter(
                    x=df_rounds["round"],
                    y=df_rounds["global_f1"],
                    mode="lines+markers",
                    name="F1-Score",
                    line=dict(color="#764ba2", width=2),
                    marker=dict(size=6),
                ))
            fig_acc.update_layout(
                title="Model Performance per Round",
                xaxis_title="Round",
                yaxis_title="Score",
                height=350,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e0e0ff"),
            )
            st.plotly_chart(fig_acc, use_container_width=True)

    with col_chart2:
        if "surviving_clients" in df_rounds.columns:
            fig_clients = go.Figure()
            fig_clients.add_trace(go.Bar(
                x=df_rounds["round"],
                y=df_rounds["total_clients"],
                name="Total",
                marker_color="#3a3a5c",
            ))
            fig_clients.add_trace(go.Bar(
                x=df_rounds["round"],
                y=df_rounds["selected_clients"],
                name="Agent-Selected",
                marker_color="#667eea",
            ))
            fig_clients.add_trace(go.Bar(
                x=df_rounds["round"],
                y=df_rounds["surviving_clients"],
                name="Post-Krum",
                marker_color="#2ecc71",
            ))
            fig_clients.update_layout(
                title="Client Participation per Round",
                xaxis_title="Round",
                yaxis_title="Clients",
                barmode="group",
                height=350,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e0e0ff"),
            )
            st.plotly_chart(fig_clients, use_container_width=True)

else:
    st.caption("No training data yet. Start a simulation to see progress charts.")


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #5a5a7a; font-size: 0.8rem;'>"
    "HALO IDS v0.1.0 | Federated Learning · Zero Data Exchange · Explainable AI"
    "</div>",
    unsafe_allow_html=True,
)
