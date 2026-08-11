"""Flower federated-learning client for HALO.

Each client loads its local data partition, trains the pruned
HybridIDS model, and reports back updated weights + validation
metrics to the server.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import flwr as fl
from flwr.common import NDArrays, Scalar

from halo.config import HaloConfig
from halo.data.dataset import FlowDataset, FlowSequenceDataset, build_dataloaders
from halo.data.partition import load_partition
from halo.models.hybrid import HybridIDS
from halo.models.pruning import apply_pruning_mask

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _set_parameters(model: nn.Module, parameters: NDArrays) -> None:
    """Load Flower-serialised numpy arrays into the model's state_dict."""
    keys = list(model.state_dict().keys())
    state_dict = OrderedDict(
        {k: torch.tensor(v) for k, v in zip(keys, parameters)}
    )
    model.load_state_dict(state_dict, strict=True)


def _get_parameters(model: nn.Module) -> NDArrays:
    """Extract model parameters as a list of numpy arrays."""
    return [val.cpu().numpy() for val in model.state_dict().values()]


# ---------------------------------------------------------------------------
# Flower Client
# ---------------------------------------------------------------------------


class HaloClient(fl.client.NumPyClient):
    """Federated learning client for the HALO IDS.

    Each instance manages one client's local data, trains the pruned
    HybridIDS model, and evaluates local performance.
    """

    def __init__(
        self,
        client_id: int,
        model: HybridIDS,
        config: HaloConfig,
        pruning_mask: Optional[Dict[str, torch.Tensor]] = None,
    ):
        self.client_id = client_id
        self.model = model
        self.cfg = config
        self.pruning_mask = pruning_mask or {}
        self.device = _get_device()
        self.model.to(self.device)

        # Load local partition
        data = load_partition(config.data.processed_dir, client_id)
        loaders = build_dataloaders(
            data,
            seq_len=config.model.seq_len,
            batch_size=config.federation.batch_size,
            train_ratio=config.data.train_ratio,
            val_ratio=config.data.val_ratio,
        )
        self.train_seq_loader: DataLoader = loaders["train_seq"]
        self.val_seq_loader: DataLoader = loaders["val_seq"]
        self.train_flat_loader: DataLoader = loaders["train_flat"]
        self.val_flat_loader: DataLoader = loaders["val_flat"]
        self.num_train = len(loaders["train_seq"].dataset)

        logger.info("Client %d initialised — %d train samples", client_id, self.num_train)

    # ----- Flower interface -----

    def get_parameters(self, config: dict) -> NDArrays:
        return _get_parameters(self.model)

    def fit(
        self,
        parameters: NDArrays,
        config: dict,
    ) -> Tuple[NDArrays, int, dict]:
        """Local training round."""
        # 1. Load global parameters
        _set_parameters(self.model, parameters)

        # 2. Apply pruning mask
        if self.pruning_mask:
            apply_pruning_mask(self.model, self.pruning_mask)

        # 3. Train
        metrics = self._train_local()

        # 4. Re-apply mask to ensure pruned weights stay zero
        if self.pruning_mask:
            apply_pruning_mask(self.model, self.pruning_mask)

        return _get_parameters(self.model), self.num_train, metrics

    def evaluate(
        self,
        parameters: NDArrays,
        config: dict,
    ) -> Tuple[float, int, dict]:
        """Local evaluation round."""
        _set_parameters(self.model, parameters)
        if self.pruning_mask:
            apply_pruning_mask(self.model, self.pruning_mask)

        loss, metrics = self._evaluate_local()
        return loss, self.num_train, metrics

    # ----- Training logic -----

    def _train_local(self) -> dict:
        """Run local training for ``local_epochs`` epochs."""
        self.model.train()
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.cfg.federation.learning_rate,
            weight_decay=self.cfg.federation.weight_decay,
        )
        ce_loss_fn = nn.CrossEntropyLoss()
        mse_loss_fn = nn.MSELoss()

        total_loss = 0.0
        total_samples = 0

        for epoch in range(self.cfg.federation.local_epochs):
            for (x_seq, y_seq), (x_flat, _) in zip(
                self.train_seq_loader, self.train_flat_loader
            ):
                x_seq = x_seq.to(self.device)
                y_seq = y_seq.to(self.device)
                x_flat = x_flat.to(self.device)

                optimizer.zero_grad()

                outputs = self.model(x_seq, x_flat)

                # Combined loss: CE for LSTM + MSE for AE
                loss_cls = ce_loss_fn(outputs["logits"], y_seq)
                loss_ae = mse_loss_fn(outputs["reconstruction"], x_flat)
                loss = loss_cls + loss_ae

                loss.backward()
                optimizer.step()

                # Re-zero pruned weights after optimizer step
                if self.pruning_mask:
                    apply_pruning_mask(self.model, self.pruning_mask)

                batch_size = x_seq.size(0)
                total_loss += loss.item() * batch_size
                total_samples += batch_size

        avg_loss = total_loss / max(total_samples, 1)
        logger.info("Client %d training: loss=%.4f", self.client_id, avg_loss)

        return {"train_loss": avg_loss}

    def _evaluate_local(self) -> Tuple[float, dict]:
        """Evaluate on local validation set, returning loss and metrics."""
        self.model.eval()
        ce_loss_fn = nn.CrossEntropyLoss()
        mse_loss_fn = nn.MSELoss()

        total_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for (x_seq, y_seq), (x_flat, _) in zip(
                self.val_seq_loader, self.val_flat_loader
            ):
                x_seq = x_seq.to(self.device)
                y_seq = y_seq.to(self.device)
                x_flat = x_flat.to(self.device)

                outputs = self.model(x_seq, x_flat)

                loss_cls = ce_loss_fn(outputs["logits"], y_seq)
                loss_ae = mse_loss_fn(outputs["reconstruction"], x_flat)
                loss = loss_cls + loss_ae

                batch_size = x_seq.size(0)
                total_loss += loss.item() * batch_size
                total += batch_size

                preds = outputs["logits"].argmax(dim=-1)
                correct += (preds == y_seq).sum().item()
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y_seq.cpu().numpy())

        avg_loss = total_loss / max(total, 1)
        accuracy = correct / max(total, 1)

        # Compute F1 (macro)
        from sklearn.metrics import f1_score
        f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

        metrics = {
            "accuracy": accuracy,
            "f1_score": f1,
            "val_loss": avg_loss,
            "client_id": self.client_id,
        }

        logger.info(
            "Client %d eval: loss=%.4f, acc=%.4f, f1=%.4f",
            self.client_id, avg_loss, accuracy, f1,
        )

        return avg_loss, metrics


# ---------------------------------------------------------------------------
# Client factory for Flower simulation
# ---------------------------------------------------------------------------


def create_client_fn(
    config: HaloConfig,
    pruning_mask: Optional[Dict[str, torch.Tensor]] = None,
):
    """Return a client factory function for ``flwr.simulation``."""

    def client_fn(cid: str) -> HaloClient:
        client_id = int(cid)
        model = HybridIDS(
            num_features=config.data.num_features,
            num_classes=config.data.num_classes,
            lstm_hidden_dim=config.model.lstm.hidden_dim,
            lstm_num_layers=config.model.lstm.num_layers,
            lstm_dropout=config.model.lstm.dropout,
            lstm_bidirectional=config.model.lstm.bidirectional,
            ae_encoder_dims=config.model.autoencoder.encoder_dims,
            ae_bottleneck_dim=config.model.autoencoder.bottleneck_dim,
            ae_decoder_dims=config.model.autoencoder.decoder_dims,
            fusion_alpha=config.model.fusion_alpha,
        )
        return HaloClient(
            client_id=client_id,
            model=model,
            config=config,
            pruning_mask=pruning_mask,
        )

    return client_fn
