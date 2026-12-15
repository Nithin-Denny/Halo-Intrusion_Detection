"""Robust asynchronous aggregation.

F08: FedSVD projection that corrects stale deltas.
F09: Krum rejection of poisoned deltas.

Also holds the global version history and aggregate(), which applies Krum
first and then FedSVD.

Tasks: 1.6, 2.6, 3.4. Owner: Divya.
"""
