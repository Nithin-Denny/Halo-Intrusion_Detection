"""Configuration loader — YAML → typed Python dataclasses."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class DataConfig:
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    cic_ids2017_dir: str = "data/raw/cic-ids2017"
    unsw_nb15_dir: str = "data/raw/unsw-nb15"
    num_features: int = 78
    num_classes: int = 15
    dirichlet_alpha: float = 0.5
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15


@dataclass
class LSTMConfig:
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.3
    bidirectional: bool = False


@dataclass
class AutoencoderConfig:
    encoder_dims: List[int] = field(default_factory=lambda: [78, 64, 32])
    bottleneck_dim: int = 16
    decoder_dims: List[int] = field(default_factory=lambda: [32, 64, 78])


@dataclass
class ModelConfig:
    lstm: LSTMConfig = field(default_factory=LSTMConfig)
    autoencoder: AutoencoderConfig = field(default_factory=AutoencoderConfig)
    fusion_alpha: float = 0.6
    seq_len: int = 10


@dataclass
class PruningConfig:
    enabled: bool = True
    amount: float = 0.3
    norm: int = 1


@dataclass
class FederationConfig:
    num_clients: int = 4
    num_rounds: int = 20
    fraction_fit: float = 1.0
    fraction_evaluate: float = 1.0
    min_fit_clients: int = 3
    min_evaluate_clients: int = 3
    min_available_clients: int = 4
    local_epochs: int = 3
    batch_size: int = 64
    learning_rate: float = 0.001
    weight_decay: float = 0.0001


@dataclass
class AggregationConfig:
    strategy: str = "fedavg_krum"
    byzantine_threshold: int = 1
    agent_selection_factor: float = 0.8
    staleness_threshold: int = 3
    staleness_decay_base: float = 1.0


@dataclass
class ExplainConfig:
    engine: str = "captum"
    captum_method: str = "integrated_gradients"
    top_k_features: int = 5
    shap_background_samples: int = 100


@dataclass
class APIConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = True


@dataclass
class DashboardConfig:
    refresh_interval_seconds: int = 5


@dataclass
class SlackConfig:
    enabled: bool = False
    url: str = ""
    severity_threshold: float = 0.8


@dataclass
class WebhooksConfig:
    slack: SlackConfig = field(default_factory=SlackConfig)


@dataclass
class LoggingConfig:
    level: str = "INFO"
    format: str = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"


@dataclass
class HaloConfig:
    """Top-level configuration container."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    pruning: PruningConfig = field(default_factory=PruningConfig)
    federation: FederationConfig = field(default_factory=FederationConfig)
    aggregation: AggregationConfig = field(default_factory=AggregationConfig)
    explain: ExplainConfig = field(default_factory=ExplainConfig)
    api: APIConfig = field(default_factory=APIConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)
    webhooks: WebhooksConfig = field(default_factory=WebhooksConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def _merge_dict_into_dataclass(dc_class, raw: dict):
    """Recursively merge a raw dict into a dataclass, respecting nested dataclasses."""
    if raw is None:
        return dc_class()

    field_types = {f.name: f.type for f in dc_class.__dataclass_fields__.values()}
    kwargs = {}

    for key, value in raw.items():
        if key not in field_types:
            logger.warning("Unknown config key '%s' — ignoring.", key)
            continue

        # Resolve the field's actual type for nested dataclasses
        ft = field_types[key]
        if isinstance(ft, str):
            # Handle forward-reference strings
            ft = globals().get(ft, str)

        if isinstance(ft, type) and hasattr(ft, "__dataclass_fields__") and isinstance(value, dict):
            kwargs[key] = _merge_dict_into_dataclass(ft, value)
        else:
            kwargs[key] = value

    return dc_class(**kwargs)


def load_config(path: Optional[str | Path] = None) -> HaloConfig:
    """Load configuration from a YAML file, falling back to defaults.

    Parameters
    ----------
    path : str or Path, optional
        Path to the YAML config file.  When *None*, looks for
        ``configs/default.yaml`` relative to the project root.

    Returns
    -------
    HaloConfig
        Fully-populated configuration object.
    """
    if path is None:
        # Walk up from this file to find the project root
        project_root = Path(__file__).resolve().parent.parent.parent
        path = project_root / "configs" / "default.yaml"

    path = Path(path)

    if not path.exists():
        logger.warning("Config file not found at %s — using defaults.", path)
        return HaloConfig()

    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    logger.info("Loaded config from %s", path)
    return _merge_dict_into_dataclass(HaloConfig, raw)
