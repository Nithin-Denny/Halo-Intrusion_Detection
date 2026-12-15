"""Peer service (F07).

One process per organization: the FastAPI endpoints in spec.md section 4.9,
the async loop (train, broadcast, receive, buffer, aggregate), telemetry, and
the malicious-peer and straggler modes used in experiments.

Tasks: 1.5, 2.5, 3.3, 5.1. Owner: Gautham.
"""
