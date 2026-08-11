"""Explainability engine for HALO — feature attribution via Captum.

Primary method: IntegratedGradients (reliable for LSTM architectures).
Fallback: SHAP GradientExplainer (if explicitly requested).

Produces per-feature importance scores that are then translated into
plain-language summaries by the templates module.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class HaloExplainer:
    """Feature-attribution wrapper for the HybridIDS model.

    Parameters
    ----------
    model : nn.Module
        The HybridIDS model (or its LSTM sub-network).
    method : str
        ``"integrated_gradients"`` (default) or ``"shap"``.
    feature_names : list[str], optional
        Human-readable names for each input feature.
    top_k : int
        Number of top contributing features to return.
    device : torch.device, optional
        Computation device.
    """

    def __init__(
        self,
        model: nn.Module,
        method: str = "integrated_gradients",
        feature_names: Optional[List[str]] = None,
        top_k: int = 5,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.method = method
        self.feature_names = feature_names
        self.top_k = top_k
        self.device = device or torch.device("cpu")
        self.model.to(self.device)
        self.model.eval()

        self._explainer = None
        self._setup()

    def _setup(self) -> None:
        """Initialise the appropriate attribution backend."""
        if self.method == "integrated_gradients":
            try:
                from captum.attr import IntegratedGradients

                # Wrap model to accept sequence input and return logits
                self._explainer = IntegratedGradients(self._forward_wrapper)
                logger.info("Captum IntegratedGradients initialised.")
            except ImportError:
                logger.error(
                    "captum not installed. Run: pip install captum"
                )
                raise

        elif self.method == "shap":
            try:
                import shap

                logger.info("SHAP backend selected (may have LSTM compatibility issues).")
                # SHAP will be initialised lazily with background data
            except ImportError:
                logger.error("shap not installed. Run: pip install shap")
                raise

        else:
            raise ValueError(f"Unknown explainability method: {self.method}")

    def _forward_wrapper(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning only logits (for Captum compatibility)."""
        # If model is HybridIDS, extract LSTM logits
        if hasattr(self.model, "lstm"):
            return self.model.lstm(x)
        return self.model(x)

    def explain(
        self,
        x: torch.Tensor,
        target_class: Optional[int] = None,
        baselines: Optional[torch.Tensor] = None,
    ) -> List[Dict]:
        """Compute feature attributions for input samples.

        Parameters
        ----------
        x : Tensor
            Input tensor, shape ``(batch, seq_len, num_features)``
            for sequence input.
        target_class : int, optional
            Class index to explain. If *None*, uses the predicted class.
        baselines : Tensor, optional
            Baseline input for IntegratedGradients (defaults to zeros).

        Returns
        -------
        list[dict]
            One dict per sample with keys:
            ``attributions``, ``top_features``, ``predicted_class``.
        """
        x = x.to(self.device)

        if target_class is None:
            with torch.no_grad():
                logits = self._forward_wrapper(x)
                target_class_tensor = logits.argmax(dim=-1)
        else:
            target_class_tensor = torch.full(
                (x.size(0),), target_class, dtype=torch.long, device=self.device,
            )

        results = []

        if self.method == "integrated_gradients":
            results = self._explain_ig(x, target_class_tensor, baselines)
        elif self.method == "shap":
            results = self._explain_shap(x, target_class_tensor)

        return results

    def _explain_ig(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        baselines: Optional[torch.Tensor],
    ) -> List[Dict]:
        """IntegratedGradients attribution."""
        if baselines is None:
            baselines = torch.zeros_like(x)

        attributions = self._explainer.attribute(
            x, baselines=baselines, target=target, n_steps=50,
        )

        # attributions shape: (batch, seq_len, num_features)
        # Aggregate over the sequence dimension (mean absolute attribution)
        attr_agg = attributions.abs().mean(dim=1).detach().cpu().numpy()

        results = []
        for i in range(attr_agg.shape[0]):
            sample_attr = attr_agg[i]
            top_idx = np.argsort(sample_attr)[::-1][: self.top_k]

            top_features = []
            for idx in top_idx:
                name = (
                    self.feature_names[idx]
                    if self.feature_names and idx < len(self.feature_names)
                    else f"Feature_{idx}"
                )
                top_features.append({
                    "feature_index": int(idx),
                    "feature_name": name,
                    "attribution": float(sample_attr[idx]),
                })

            results.append({
                "attributions": sample_attr.tolist(),
                "top_features": top_features,
                "predicted_class": int(target[i].item()),
            })

        return results

    def _explain_shap(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
    ) -> List[Dict]:
        """SHAP GradientExplainer fallback."""
        import shap

        # Use first 100 samples as background
        background = x[:min(100, len(x))]

        try:
            explainer = shap.GradientExplainer(
                self.model, background,
            )
            shap_values = explainer.shap_values(x)

            if isinstance(shap_values, list):
                # Multi-class: pick the target class's SHAP values
                shap_array = np.array(shap_values)  # (num_classes, batch, ...)
            else:
                shap_array = shap_values

        except Exception as e:
            logger.warning("SHAP failed: %s. Falling back to gradient-based approximation.", e)
            return self._fallback_gradient(x, target)

        results = []
        for i in range(x.size(0)):
            tc = int(target[i].item())
            if shap_array.ndim >= 3 and shap_array.shape[0] > tc:
                sample_vals = np.abs(shap_array[tc, i]).mean(axis=0) if shap_array[tc, i].ndim > 1 else np.abs(shap_array[tc, i])
            else:
                sample_vals = np.abs(shap_array[i]).mean(axis=0) if shap_array[i].ndim > 1 else np.abs(shap_array[i])

            top_idx = np.argsort(sample_vals)[::-1][: self.top_k]
            top_features = []
            for idx in top_idx:
                name = (
                    self.feature_names[idx]
                    if self.feature_names and idx < len(self.feature_names)
                    else f"Feature_{idx}"
                )
                top_features.append({
                    "feature_index": int(idx),
                    "feature_name": name,
                    "attribution": float(sample_vals[idx]),
                })

            results.append({
                "attributions": sample_vals.tolist(),
                "top_features": top_features,
                "predicted_class": tc,
            })

        return results

    def _fallback_gradient(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
    ) -> List[Dict]:
        """Simple gradient-based attribution as last-resort fallback."""
        x_grad = x.clone().requires_grad_(True)
        logits = self._forward_wrapper(x_grad)

        results = []
        for i in range(x.size(0)):
            self.model.zero_grad()
            logits[i, target[i]].backward(retain_graph=True)
            grad = x_grad.grad[i].abs().mean(dim=0).detach().cpu().numpy()

            top_idx = np.argsort(grad)[::-1][: self.top_k]
            top_features = []
            for idx in top_idx:
                name = (
                    self.feature_names[idx]
                    if self.feature_names and idx < len(self.feature_names)
                    else f"Feature_{idx}"
                )
                top_features.append({
                    "feature_index": int(idx),
                    "feature_name": name,
                    "attribution": float(grad[idx]),
                })

            results.append({
                "attributions": grad.tolist(),
                "top_features": top_features,
                "predicted_class": int(target[i].item()),
            })

        return results
