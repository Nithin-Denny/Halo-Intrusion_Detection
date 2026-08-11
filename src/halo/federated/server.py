"""Flower server orchestration for HALO federated learning.

Sets up the global model, computes the pruning mask, configures the
custom aggregation strategy, and runs the FL simulation.
"""

from __future__ import annotations

import json
import logging
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

import flwr as fl
from flwr.common import ndarrays_to_parameters

from halo.config import HaloConfig, load_config
from halo.federated.client import create_client_fn
from halo.federated.strategy import HaloStrategy
from halo.models.hybrid import HybridIDS
from halo.models.pruning import compute_pruning_mask, get_pruned_parameter_count

logger = logging.getLogger(__name__)


def _build_global_model(cfg: HaloConfig) -> HybridIDS:
    """Instantiate the global HybridIDS model from config."""
    model = HybridIDS(
        num_features=cfg.data.num_features,
        num_classes=cfg.data.num_classes,
        lstm_hidden_dim=cfg.model.lstm.hidden_dim,
        lstm_num_layers=cfg.model.lstm.num_layers,
        lstm_dropout=cfg.model.lstm.dropout,
        lstm_bidirectional=cfg.model.lstm.bidirectional,
        ae_encoder_dims=cfg.model.autoencoder.encoder_dims,
        ae_bottleneck_dim=cfg.model.autoencoder.bottleneck_dim,
        ae_decoder_dims=cfg.model.autoencoder.decoder_dims,
        fusion_alpha=cfg.model.fusion_alpha,
    )
    return model


def run_simulation(config_path: Optional[str] = None) -> dict:
    """Execute a full federated learning simulation.

    Parameters
    ----------
    config_path : str, optional
        Path to YAML config.  Falls back to ``configs/default.yaml``.

    Returns
    -------
    dict
        Simulation results including per-round metrics and final model path.
    """
    cfg = load_config(config_path)

    # ------------------------------------------------------------------
    # 1. Initialise global model
    # ------------------------------------------------------------------
    logger.info("Initialising global HybridIDS model …")
    global_model = _build_global_model(cfg)

    # ------------------------------------------------------------------
    # 2. Zero-shot pruning
    # ------------------------------------------------------------------
    pruning_mask: Dict[str, torch.Tensor] = {}
    if cfg.pruning.enabled:
        logger.info("Computing zero-shot pruning mask (amount=%.0f%%) …",
                     cfg.pruning.amount * 100)
        pruning_mask = compute_pruning_mask(
            global_model,
            amount=cfg.pruning.amount,
            norm=cfg.pruning.norm,
        )
        stats = get_pruned_parameter_count(global_model, pruning_mask)
        logger.info("Pruning stats: %s", stats)

    # ------------------------------------------------------------------
    # 3. Extract initial parameters
    # ------------------------------------------------------------------
    initial_params = [
        val.cpu().numpy() for val in global_model.state_dict().values()
    ]

    # ------------------------------------------------------------------
    # 4. Configure strategy
    # ------------------------------------------------------------------
    strategy = HaloStrategy(
        byzantine_threshold=cfg.aggregation.byzantine_threshold,
        agent_selection_factor=cfg.aggregation.agent_selection_factor,
        fraction_fit=cfg.federation.fraction_fit,
        fraction_evaluate=cfg.federation.fraction_evaluate,
        min_fit_clients=cfg.federation.min_fit_clients,
        min_evaluate_clients=cfg.federation.min_evaluate_clients,
        min_available_clients=cfg.federation.min_available_clients,
        initial_parameters=ndarrays_to_parameters(initial_params),
    )

    # ------------------------------------------------------------------
    # 5. Run FL simulation
    # ------------------------------------------------------------------
    logger.info(
        "Starting FL simulation: %d rounds, %d clients",
        cfg.federation.num_rounds, cfg.federation.num_clients,
    )

    client_fn = create_client_fn(cfg, pruning_mask)

    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=cfg.federation.num_clients,
        config=fl.server.ServerConfig(num_rounds=cfg.federation.num_rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.0},
    )

    # ------------------------------------------------------------------
    # 6. Save results
    # ------------------------------------------------------------------
    results_dir = Path(cfg.data.processed_dir).parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save final model
    model_path = results_dir / "global_model.pt"
    torch.save(global_model.state_dict(), model_path)
    logger.info("Saved global model → %s", model_path)

    # Save round metrics
    metrics_path = results_dir / "round_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(strategy.round_metrics, f, indent=2, default=str)
    logger.info("Saved round metrics → %s", metrics_path)

    # Save pruning mask
    if pruning_mask:
        mask_path = results_dir / "pruning_mask.pt"
        torch.save(pruning_mask, mask_path)
        logger.info("Saved pruning mask → %s", mask_path)

    return {
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
        "round_metrics": strategy.round_metrics,
        "history": history,
    }
