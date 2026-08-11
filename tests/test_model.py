"""Unit tests for HALO models — LSTM, Autoencoder, HybridIDS."""

import pytest
import torch

from halo.models.lstm_classifier import LSTMClassifier
from halo.models.autoencoder import Autoencoder
from halo.models.hybrid import HybridIDS


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

NUM_FEATURES = 78
NUM_CLASSES = 15
BATCH_SIZE = 4
SEQ_LEN = 10


@pytest.fixture
def lstm():
    return LSTMClassifier(
        num_features=NUM_FEATURES,
        hidden_dim=64,
        num_layers=2,
        num_classes=NUM_CLASSES,
        dropout=0.1,
    )


@pytest.fixture
def autoencoder():
    return Autoencoder(
        encoder_dims=[NUM_FEATURES, 64, 32],
        bottleneck_dim=16,
        decoder_dims=[32, 64, NUM_FEATURES],
    )


@pytest.fixture
def hybrid():
    return HybridIDS(
        num_features=NUM_FEATURES,
        num_classes=NUM_CLASSES,
        lstm_hidden_dim=64,
        lstm_num_layers=2,
        lstm_dropout=0.1,
        ae_encoder_dims=[NUM_FEATURES, 64, 32],
        ae_bottleneck_dim=16,
        ae_decoder_dims=[32, 64, NUM_FEATURES],
    )


# ---------------------------------------------------------------------------
# LSTM Tests
# ---------------------------------------------------------------------------


class TestLSTMClassifier:
    def test_output_shape(self, lstm):
        x = torch.randn(BATCH_SIZE, SEQ_LEN, NUM_FEATURES)
        logits = lstm(x)
        assert logits.shape == (BATCH_SIZE, NUM_CLASSES)

    def test_gradient_flow(self, lstm):
        x = torch.randn(BATCH_SIZE, SEQ_LEN, NUM_FEATURES)
        logits = lstm(x)
        loss = logits.sum()
        loss.backward()

        # Check that gradients flow to LSTM weights
        for name, param in lstm.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"

    def test_bidirectional(self):
        model = LSTMClassifier(
            num_features=NUM_FEATURES,
            hidden_dim=64,
            num_layers=1,
            num_classes=NUM_CLASSES,
            bidirectional=True,
        )
        x = torch.randn(BATCH_SIZE, SEQ_LEN, NUM_FEATURES)
        logits = model(x)
        assert logits.shape == (BATCH_SIZE, NUM_CLASSES)


# ---------------------------------------------------------------------------
# Autoencoder Tests
# ---------------------------------------------------------------------------


class TestAutoencoder:
    def test_output_shape(self, autoencoder):
        x = torch.randn(BATCH_SIZE, NUM_FEATURES)
        reconstruction, bottleneck = autoencoder(x)
        assert reconstruction.shape == (BATCH_SIZE, NUM_FEATURES)
        assert bottleneck.shape == (BATCH_SIZE, 16)

    def test_anomaly_score_shape(self, autoencoder):
        x = torch.randn(BATCH_SIZE, NUM_FEATURES)
        scores = autoencoder.anomaly_score(x)
        assert scores.shape == (BATCH_SIZE,)
        assert (scores >= 0).all()

    def test_gradient_flow(self, autoencoder):
        x = torch.randn(BATCH_SIZE, NUM_FEATURES)
        reconstruction, _ = autoencoder(x)
        loss = torch.nn.functional.mse_loss(reconstruction, x)
        loss.backward()

        for name, param in autoencoder.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"


# ---------------------------------------------------------------------------
# Hybrid IDS Tests
# ---------------------------------------------------------------------------


class TestHybridIDS:
    def test_forward_output_keys(self, hybrid):
        x_seq = torch.randn(BATCH_SIZE, SEQ_LEN, NUM_FEATURES)
        outputs = hybrid(x_seq)

        expected_keys = {"logits", "probs", "reconstruction",
                         "anomaly_score", "severity_score"}
        assert set(outputs.keys()) == expected_keys

    def test_forward_shapes(self, hybrid):
        x_seq = torch.randn(BATCH_SIZE, SEQ_LEN, NUM_FEATURES)
        outputs = hybrid(x_seq)

        assert outputs["logits"].shape == (BATCH_SIZE, NUM_CLASSES)
        assert outputs["probs"].shape == (BATCH_SIZE, NUM_CLASSES)
        assert outputs["reconstruction"].shape == (BATCH_SIZE, NUM_FEATURES)
        assert outputs["anomaly_score"].shape == (BATCH_SIZE,)
        assert outputs["severity_score"].shape == (BATCH_SIZE,)

    def test_severity_bounded(self, hybrid):
        x_seq = torch.randn(BATCH_SIZE, SEQ_LEN, NUM_FEATURES)
        outputs = hybrid(x_seq)
        severity = outputs["severity_score"]
        assert (severity >= 0).all()
        assert (severity <= 1).all()

    def test_classify(self, hybrid):
        x_seq = torch.randn(BATCH_SIZE, SEQ_LEN, NUM_FEATURES)
        preds = hybrid.classify(x_seq)
        assert preds.shape == (BATCH_SIZE,)
        assert (preds >= 0).all()
        assert (preds < NUM_CLASSES).all()

    def test_with_flat_input(self, hybrid):
        x_seq = torch.randn(BATCH_SIZE, SEQ_LEN, NUM_FEATURES)
        x_flat = torch.randn(BATCH_SIZE, NUM_FEATURES)
        outputs = hybrid(x_seq, x_flat)
        assert outputs["reconstruction"].shape == (BATCH_SIZE, NUM_FEATURES)
