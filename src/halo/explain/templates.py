"""Plain-language explanation templates for HALO alerts.

Maps top-K feature attributions from the explainer into
human-readable text summaries suitable for the dashboard and
webhook notifications.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# CIC-IDS2017 feature name → human-readable description
# ---------------------------------------------------------------------------

FEATURE_DESCRIPTIONS: Dict[str, str] = {
    # Flow-level metadata
    "Destination Port": "destination port number",
    "Flow Duration": "connection duration",
    "Total Fwd Packets": "total forward packets",
    "Total Backward Packets": "total backward packets",
    "Total Length of Fwd Packets": "total forward payload size",
    "Total Length of Bwd Packets": "total backward payload size",
    "Fwd Packet Length Max": "maximum forward packet size",
    "Fwd Packet Length Min": "minimum forward packet size",
    "Fwd Packet Length Mean": "average forward packet size",
    "Fwd Packet Length Std": "forward packet size variability",
    "Bwd Packet Length Max": "maximum backward packet size",
    "Bwd Packet Length Min": "minimum backward packet size",
    "Bwd Packet Length Mean": "average backward packet size",
    "Bwd Packet Length Std": "backward packet size variability",
    "Flow Bytes/s": "flow data rate (bytes/sec)",
    "Flow Packets/s": "flow packet rate (packets/sec)",
    "Flow IAT Mean": "average inter-arrival time",
    "Flow IAT Std": "inter-arrival time variability",
    "Flow IAT Max": "maximum inter-arrival time",
    "Flow IAT Min": "minimum inter-arrival time",
    "Fwd IAT Total": "total forward inter-arrival time",
    "Fwd IAT Mean": "average forward inter-arrival time",
    "Fwd IAT Std": "forward inter-arrival time variability",
    "Fwd IAT Max": "maximum forward inter-arrival time",
    "Fwd IAT Min": "minimum forward inter-arrival time",
    "Bwd IAT Total": "total backward inter-arrival time",
    "Bwd IAT Mean": "average backward inter-arrival time",
    "Bwd IAT Std": "backward inter-arrival time variability",
    "Bwd IAT Max": "maximum backward inter-arrival time",
    "Bwd IAT Min": "minimum backward inter-arrival time",
    # TCP flags
    "Fwd PSH Flags": "forward PSH flag count",
    "Bwd PSH Flags": "backward PSH flag count",
    "Fwd URG Flags": "forward URG flag count",
    "Bwd URG Flags": "backward URG flag count",
    "Fwd Header Length": "forward header length",
    "Bwd Header Length": "backward header length",
    "Fwd Packets/s": "forward packet rate",
    "Bwd Packets/s": "backward packet rate",
    "Min Packet Length": "minimum packet length",
    "Max Packet Length": "maximum packet length",
    "Packet Length Mean": "average packet length",
    "Packet Length Std": "packet length variability",
    "Packet Length Variance": "packet length variance",
    "FIN Flag Count": "FIN flag count",
    "SYN Flag Count": "SYN flag count",
    "RST Flag Count": "RST flag count",
    "PSH Flag Count": "PSH flag count",
    "ACK Flag Count": "ACK flag count",
    "URG Flag Count": "URG flag count",
    "CWE Flag Count": "CWE flag count",
    "ECE Flag Count": "ECE flag count",
    "Down/Up Ratio": "download-to-upload ratio",
    "Average Packet Size": "average packet size",
    "Avg Fwd Segment Size": "average forward segment size",
    "Avg Bwd Segment Size": "average backward segment size",
    "Fwd Avg Bytes/Bulk": "forward average bytes per bulk",
    "Fwd Avg Packets/Bulk": "forward average packets per bulk",
    "Fwd Avg Bulk Rate": "forward average bulk rate",
    "Bwd Avg Bytes/Bulk": "backward average bytes per bulk",
    "Bwd Avg Packets/Bulk": "backward average packets per bulk",
    "Bwd Avg Bulk Rate": "backward average bulk rate",
    "Subflow Fwd Packets": "subflow forward packet count",
    "Subflow Fwd Bytes": "subflow forward byte count",
    "Subflow Bwd Packets": "subflow backward packet count",
    "Subflow Bwd Bytes": "subflow backward byte count",
    "Init_Win_bytes_forward": "initial TCP window size (forward)",
    "Init_Win_bytes_backward": "initial TCP window size (backward)",
    "act_data_pkt_fwd": "forward data packets with payload",
    "min_seg_size_forward": "minimum forward segment size",
    "Active Mean": "average active period duration",
    "Active Std": "active period variability",
    "Active Max": "maximum active period",
    "Active Min": "minimum active period",
    "Idle Mean": "average idle period duration",
    "Idle Std": "idle period variability",
    "Idle Max": "maximum idle period",
    "Idle Min": "minimum idle period",
}

# ---------------------------------------------------------------------------
# Severity classification
# ---------------------------------------------------------------------------

SEVERITY_LEVELS = {
    "CRITICAL": (0.85, 1.0),
    "HIGH": (0.65, 0.85),
    "MEDIUM": (0.40, 0.65),
    "LOW": (0.0, 0.40),
}


def classify_severity(score: float) -> str:
    """Map a severity score ∈ [0, 1] to a human-readable level."""
    for level, (low, high) in SEVERITY_LEVELS.items():
        if low <= score <= high:
            return level
    return "LOW"


# ---------------------------------------------------------------------------
# Attack class → description
# ---------------------------------------------------------------------------

ATTACK_DESCRIPTIONS: Dict[str, str] = {
    "BENIGN": "normal traffic",
    "Bot": "botnet command-and-control activity",
    "DDoS": "distributed denial-of-service attack",
    "DoS GoldenEye": "DoS attack (GoldenEye HTTP flood)",
    "DoS Hulk": "DoS attack (Hulk HTTP flood)",
    "DoS Slowhttptest": "DoS attack (slow HTTP test)",
    "DoS slowloris": "DoS attack (Slowloris)",
    "FTP-Patator": "brute-force FTP login attempt",
    "Heartbleed": "Heartbleed TLS vulnerability exploit",
    "Infiltration": "network infiltration / lateral movement",
    "PortScan": "port scanning / reconnaissance",
    "SSH-Patator": "brute-force SSH login attempt",
    "Web Attack - Brute Force": "web application brute-force attack",
    "Web Attack - SQL Injection": "SQL injection attack",
    "Web Attack - XSS": "cross-site scripting (XSS) attack",
}


# ---------------------------------------------------------------------------
# Template engine
# ---------------------------------------------------------------------------


def generate_explanation(
    top_features: List[Dict],
    severity_score: float,
    predicted_class: Optional[str] = None,
    feature_values: Optional[Dict[str, float]] = None,
) -> str:
    """Generate a plain-language explanation from feature attributions.

    Parameters
    ----------
    top_features : list[dict]
        Each dict has ``feature_name``, ``attribution``,
        ``feature_index``.
    severity_score : float
        Combined severity score from the HybridIDS model.
    predicted_class : str, optional
        Predicted attack class name (e.g., "DDoS").
    feature_values : dict, optional
        Actual feature values (for σ-deviation reporting).

    Returns
    -------
    str
        Human-readable explanation paragraph.
    """
    severity = classify_severity(severity_score)

    # Build feature clause list
    feature_clauses = []
    for feat in top_features:
        name = feat["feature_name"]
        desc = FEATURE_DESCRIPTIONS.get(name, name.lower().replace("_", " "))
        attr = feat["attribution"]

        direction = "unusually high" if attr > 0 else "unusually low"

        # Include actual value deviation if available
        if feature_values and name in feature_values:
            val = feature_values[name]
            clause = f"{direction} {desc} ({name}: {val:+.1f}σ)"
        else:
            clause = f"{direction} {desc}"

        feature_clauses.append(clause)

    # Build the summary
    feature_text = ", ".join(feature_clauses[:-1])
    if len(feature_clauses) > 1:
        feature_text += f", and {feature_clauses[-1]}"
    elif feature_clauses:
        feature_text = feature_clauses[0]
    else:
        feature_text = "multiple anomalous network characteristics"

    # Attack context
    if predicted_class and predicted_class in ATTACK_DESCRIPTIONS:
        attack_desc = ATTACK_DESCRIPTIONS[predicted_class]
        attack_clause = f", consistent with {attack_desc}"
    elif predicted_class and predicted_class != "BENIGN":
        attack_clause = f", classified as {predicted_class} activity"
    else:
        attack_clause = ""

    summary = (
        f"🔒 [{severity}] Flagged due to {feature_text}"
        f"{attack_clause}."
    )

    return summary


def generate_alert_summary(
    top_features: List[Dict],
    severity_score: float,
    predicted_class: Optional[str] = None,
) -> Dict:
    """Generate a structured alert summary dict for API/webhook consumption.

    Returns
    -------
    dict with ``severity``, ``severity_score``, ``summary_text``,
    ``top_features``, ``predicted_class``.
    """
    severity = classify_severity(severity_score)
    summary_text = generate_explanation(
        top_features, severity_score, predicted_class,
    )

    return {
        "severity": severity,
        "severity_score": round(severity_score, 4),
        "summary_text": summary_text,
        "top_features": top_features,
        "predicted_class": predicted_class or "Unknown",
    }
