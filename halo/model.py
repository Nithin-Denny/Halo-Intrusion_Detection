"""Hybrid local model.

F03: LSTM classifier for known attacks.
F04: Autoencoder trained on benign traffic for zero-day anomalies.
F05: fusion of both outputs into a risk score and severity.

Also holds local training and the single predict() interface.

Tasks: 1.4, 2.3, 2.4, 3.1, 3.2, 4.4. Owner: Nithin.
"""
