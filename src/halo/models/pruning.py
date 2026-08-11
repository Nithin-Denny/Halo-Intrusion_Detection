"""Zero-shot structured pruning for the HALO Hybrid IDS model.

Server-side pruning computes an L₁-norm structured mask on the
initialized (or partially-trained) model *without* accessing any
client data — hence "zero-shot".  The mask is broadcast to clients
who apply it before every local training round.
"""

from __future__ import annotations

import copy
import logging
from collections import OrderedDict
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

logger = logging.getLogger(__name__)

# Layer types eligible for structured pruning
_PRUNABLE_TYPES = (nn.Linear, nn.Conv1d, nn.Conv2d)


def compute_pruning_mask(
    model: nn.Module,
    amount: float = 0.3,
    norm: int = 1,
) -> Dict[str, torch.Tensor]:
    """Compute a structured pruning mask on *model* (server-side, zero-shot).

    Uses ``torch.nn.utils.prune.ln_structured`` with the given Lₙ-norm.
    For ``nn.Linear`` layers, pruning is applied along ``dim=0`` (output neurons).
    For ``nn.LSTM`` layers, pruning is applied to ``weight_ih_lN`` and
    ``weight_hh_lN`` along ``dim=0`` (hidden units within each gate block).

    Parameters
    ----------
    model : nn.Module
        The model to prune (a deepcopy is made; the original is untouched).
    amount : float
        Fraction of structures (neurons / hidden units) to prune ∈ (0, 1).
    norm : int
        Norm type for importance scoring (1 = L₁, 2 = L₂).

    Returns
    -------
    mask : dict[str, Tensor]
        Mapping of ``"module_name.weight_mask"`` → boolean mask tensor.
    """
    # Work on a copy so the original model is not mutated
    pruned_model = copy.deepcopy(model)
    mask: Dict[str, torch.Tensor] = {}

    for name, module in pruned_model.named_modules():
        if isinstance(module, _PRUNABLE_TYPES):
            # Structured pruning along output dimension
            prune.ln_structured(module, name="weight", amount=amount, n=norm, dim=0)
            mask_key = f"{name}.weight_mask"
            mask[mask_key] = module.weight_mask.detach().clone()
            # Remove the pruning reparametrisation from the copy
            prune.remove(module, "weight")
            logger.debug("Pruned %s (Linear/Conv): mask shape %s", name, mask[mask_key].shape)

        elif isinstance(module, nn.LSTM):
            # LSTM has weight_ih_lN and weight_hh_lN for each layer N
            for layer_idx in range(module.num_layers):
                for weight_type in ("weight_ih_l", "weight_hh_l"):
                    param_name = f"{weight_type}{layer_idx}"
                    if hasattr(module, param_name):
                        prune.ln_structured(
                            module, name=param_name, amount=amount, n=norm, dim=0,
                        )
                        mask_key = f"{name}.{param_name}_mask"
                        mask[mask_key] = getattr(module, f"{param_name}_mask").detach().clone()
                        prune.remove(module, param_name)
                        logger.debug(
                            "Pruned %s.%s (LSTM): mask shape %s",
                            name, param_name, mask[mask_key].shape,
                        )

    total_params = sum(p.numel() for p in model.parameters())
    pruned_params = sum((m == 0).sum().item() for m in mask.values())
    logger.info(
        "Pruning complete: %d / %d params masked (%.1f%%)",
        pruned_params, total_params, 100 * pruned_params / max(total_params, 1),
    )

    return mask


def apply_pruning_mask(
    model: nn.Module,
    mask: Dict[str, torch.Tensor],
) -> None:
    """Apply a pre-computed pruning mask to a model **in-place**.

    Should be called on the client before local training begins,
    and after every optimizer step to re-zero pruned weights.

    Parameters
    ----------
    model : nn.Module
        The model whose weights will be masked.
    mask : dict[str, Tensor]
        As returned by :func:`compute_pruning_mask`.
    """
    state_dict = model.state_dict()

    for mask_key, mask_tensor in mask.items():
        # mask_key looks like "lstm.weight_ih_l0_mask"
        # The corresponding weight key is "lstm.weight_ih_l0"
        weight_key = mask_key.replace("_mask", "")
        if weight_key in state_dict:
            device = state_dict[weight_key].device
            mask_tensor = mask_tensor.to(device)
            state_dict[weight_key] = state_dict[weight_key] * mask_tensor

    model.load_state_dict(state_dict)


def get_pruned_parameter_count(
    model: nn.Module,
    mask: Dict[str, torch.Tensor],
) -> Dict[str, int]:
    """Report parameter counts before and after pruning.

    Returns
    -------
    dict with ``total``, ``pruned``, ``active``, ``compression_pct``.
    """
    total = sum(p.numel() for p in model.parameters())
    pruned = sum((m == 0).sum().item() for m in mask.values())
    active = total - pruned

    return {
        "total": total,
        "pruned": pruned,
        "active": active,
        "compression_pct": round(100 * pruned / max(total, 1), 2),
    }
