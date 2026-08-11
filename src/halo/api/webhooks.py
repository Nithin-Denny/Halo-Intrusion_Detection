"""Slack webhook integration for high-severity alert notifications.

Sends rich Block Kit formatted messages to a configured Slack
webhook URL when a detection exceeds the severity threshold.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import httpx

from halo.api.schemas import DetectionAlert

logger = logging.getLogger(__name__)

# Severity → emoji mapping
_SEVERITY_EMOJI = {
    "CRITICAL": "⚫",
    "HIGH": "🔴",
    "MEDIUM": "🟡",
    "LOW": "🟢",
}


class SlackWebhook:
    """Sends alert notifications to Slack via incoming webhook.

    Parameters
    ----------
    webhook_url : str
        Slack incoming webhook URL.
    severity_threshold : float
        Only send alerts with ``severity_score >= threshold``.
    """

    def __init__(
        self,
        webhook_url: str,
        severity_threshold: float = 0.8,
    ):
        self.webhook_url = webhook_url
        self.severity_threshold = severity_threshold

        if not webhook_url:
            logger.warning("Slack webhook URL is empty — notifications disabled.")

    async def send_alert(self, alert: DetectionAlert) -> bool:
        """Send an alert to Slack if it exceeds the severity threshold.

        Returns True if the message was sent successfully.
        """
        if not self.webhook_url:
            return False

        if alert.severity_score < self.severity_threshold:
            logger.debug(
                "Alert %s below threshold (%.2f < %.2f) — skipping Slack.",
                alert.alert_id, alert.severity_score, self.severity_threshold,
            )
            return False

        emoji = _SEVERITY_EMOJI.get(alert.severity, "🔵")
        payload = self._build_payload(alert, emoji)

        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    self.webhook_url,
                    json=payload,
                    timeout=10.0,
                )
                response.raise_for_status()
                logger.info("Slack alert sent for %s (severity: %s)",
                             alert.alert_id, alert.severity)
                return True
        except httpx.HTTPError as e:
            logger.error("Failed to send Slack alert: %s", e)
            return False

    @staticmethod
    def _build_payload(alert: DetectionAlert, emoji: str) -> dict:
        """Build a Slack Block Kit payload."""
        blocks = [
            {
                "type": "header",
                "text": {
                    "type": "plain_text",
                    "text": f"{emoji} HALO IDS Alert — {alert.severity}",
                    "emoji": True,
                },
            },
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": alert.shap_summary or "No explanation available.",
                },
            },
            {
                "type": "section",
                "fields": [
                    {
                        "type": "mrkdwn",
                        "text": f"*Severity Score:*\n`{alert.severity_score:.4f}`",
                    },
                    {
                        "type": "mrkdwn",
                        "text": f"*Classification:*\n`{alert.predicted_class}`",
                    },
                    {
                        "type": "mrkdwn",
                        "text": f"*Alert ID:*\n`{alert.alert_id}`",
                    },
                    {
                        "type": "mrkdwn",
                        "text": f"*Timestamp:*\n`{alert.timestamp.isoformat()}`",
                    },
                ],
            },
        ]

        # Add flow metadata if available
        if alert.source_ip or alert.dest_ip:
            flow_text = []
            if alert.source_ip:
                flow_text.append(f"*Source:* `{alert.source_ip}:{alert.source_port or '?'}`")
            if alert.dest_ip:
                flow_text.append(f"*Dest:* `{alert.dest_ip}:{alert.dest_port or '?'}`")
            if alert.protocol:
                flow_text.append(f"*Protocol:* `{alert.protocol}`")

            blocks.append({
                "type": "context",
                "elements": [
                    {"type": "mrkdwn", "text": " | ".join(flow_text)},
                ],
            })

        # Top contributing features
        if alert.top_features:
            feature_lines = "\n".join(
                f"• `{f.feature_name}` — attribution: `{f.attribution:.4f}`"
                for f in alert.top_features[:5]
            )
            blocks.append({
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": f"*Top Contributing Features:*\n{feature_lines}",
                },
            })

        blocks.append({"type": "divider"})

        return {"blocks": blocks}
