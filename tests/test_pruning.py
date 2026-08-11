"""Unit tests for zero-shot structured pruning."""

import pytest
import torch

from halo.models.hybrid import HybridIDS
from halo.models.pruning import (
    apply_pruning_mask,
    compute_pruning_mask,
    get_pruned_parameter_count,
)

NUM_FEATURES = 78
NUM_CLASSES = 15


@pytest.fixture
def model():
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


class TestPruning:
    def test_mask_generation(self, model):
        """Pruning mask should be a non-empty dict of tensors."""
        mask = compute_pruning_mask(model, amount=0.3, norm=1)
        assert len(mask) > 0
        for key, tensor in mask.items():
            assert isinstance(tensor, torch.Tensor)
            assert key.endswith("_mask")

    def test_mask_contains_zeros(self, model):
        """At least some elements should be pruned (zeroed)."""
        mask = compute_pruning_mask(model, amount=0.3, norm=1)
        total_zeros = sum((m == 0).sum().item() for m in mask.values())
        assert total_zeros > 0

    def test_apply_mask(self, model):
        """After applying the mask, pruned weights should be zero."""
        mask = compute_pruning_mask(model, amount=0.3, norm=1)
        apply_pruning_mask(model, mask)

        state_dict = model.state_dict()
        for mask_key, mask_tensor in mask.items():
            weight_key = mask_key.replace("_mask", "")
            if weight_key in state_dict:
                weight = state_dict[weight_key]
                # Where mask is 0, weight should be 0
                zero_positions = mask_tensor == 0
                if zero_positions.any():
                    assert (weight[zero_positions] == 0).all(), (
                        f"Pruned weights not zero in {weight_key}"
                    )

    def test_mask_survives_training_step(self, model):
        """Pruned weights should remain zero after an optimizer step + re-mask."""
        mask = compute_pruning_mask(model, amount=0.3, norm=1)
        apply_pruning_mask(model, mask)

        # Simulate a training step
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        x = torch.randn(2, 10, NUM_FEATURES)
        outputs = model(x)
        loss = outputs["logits"].sum() + outputs["anomaly_score"].sum()
        loss.backward()
        optimizer.step()

        # Re-apply mask (as done in the client)
        apply_pruning_mask(model, mask)

        # Verify zeros still hold
        state_dict = model.state_dict()
        for mask_key, mask_tensor in mask.items():
            weight_key = mask_key.replace("_mask", "")
            if weight_key in state_dict:
                weight = state_dict[weight_key]
                zero_positions = mask_tensor == 0
                if zero_positions.any():
                    assert (weight[zero_positions] == 0).all()

    def test_parameter_count(self, model):
        """Parameter count report should be consistent."""
        mask = compute_pruning_mask(model, amount=0.3, norm=1)
        stats = get_pruned_parameter_count(model, mask)

        assert stats["total"] > 0
        assert stats["pruned"] > 0
        assert stats["active"] == stats["total"] - stats["pruned"]
        assert 0 < stats["compression_pct"] < 100

    def test_higher_pruning_removes_more(self, model):
        """30% pruning should remove fewer params than 50%."""
        mask_30 = compute_pruning_mask(model, amount=0.3, norm=1)
        mask_50 = compute_pruning_mask(model, amount=0.5, norm=1)

        pruned_30 = sum((m == 0).sum().item() for m in mask_30.values())
        pruned_50 = sum((m == 0).sum().item() for m in mask_50.values())

        assert pruned_50 >= pruned_30
