"""End-to-end HALO FL simulation runner.

Usage:
    python scripts/run_simulation.py [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure src/ is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from halo.config import load_config


def setup_logging(level: str = "INFO") -> None:
    """Configure root logger."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler()],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="HALO Federated Learning Simulation")
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--preprocess-only", action="store_true",
        help="Only run data preprocessing, then exit.",
    )
    parser.add_argument(
        "--skip-preprocess", action="store_true",
        help="Skip data preprocessing (assumes data is already prepared).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg.logging.level)

    logger = logging.getLogger("halo.runner")
    logger.info("=" * 60)
    logger.info("  HALO — Federated Learning IDS Simulation")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Step 1: Data Preprocessing & Partitioning
    # ------------------------------------------------------------------
    if not args.skip_preprocess:
        logger.info("\n📦 Step 1: Data Preprocessing & Partitioning")
        logger.info("-" * 40)

        from halo.data.preprocess import preprocess_cicids2017
        from halo.data.partition import dirichlet_partition, save_partitions

        processed_dir = Path(cfg.data.processed_dir)
        cic_output = processed_dir / "cicids2017_cleaned.parquet"

        if not cic_output.exists():
            try:
                df, le, scaler = preprocess_cicids2017(
                    cfg.data.cic_ids2017_dir,
                    cic_output,
                )
            except FileNotFoundError:
                logger.warning(
                    "⚠️  CIC-IDS2017 dataset not found at %s. "
                    "Generating synthetic data for demonstration …",
                    cfg.data.cic_ids2017_dir,
                )
                df = _generate_synthetic_data(cfg)
                df.to_parquet(cic_output, index=False)
        else:
            import pandas as pd
            df = pd.read_parquet(cic_output)
            logger.info("Loaded existing preprocessed data: %s rows", f"{len(df):,}")

        # Partition
        client_0_path = processed_dir / "client_0" / "data.parquet"
        if not client_0_path.exists():
            partitions = dirichlet_partition(
                df,
                num_clients=cfg.federation.num_clients,
                alpha=cfg.data.dirichlet_alpha,
            )
            save_partitions(partitions, processed_dir)
        else:
            logger.info("Partitions already exist — skipping.")

        if args.preprocess_only:
            logger.info("✅ Preprocessing complete. Exiting.")
            return

    # ------------------------------------------------------------------
    # Step 2: Run FL Simulation
    # ------------------------------------------------------------------
    logger.info("\n🚀 Step 2: Federated Learning Simulation")
    logger.info("-" * 40)

    from halo.federated.server import run_simulation

    results = run_simulation(args.config)

    logger.info("\n✅ Simulation Complete!")
    logger.info("  Model saved: %s", results.get("model_path"))
    logger.info("  Metrics saved: %s", results.get("metrics_path"))

    # ------------------------------------------------------------------
    # Step 3: Summary
    # ------------------------------------------------------------------
    round_metrics = results.get("round_metrics", [])
    if round_metrics:
        logger.info("\n📊 Per-Round Summary:")
        for rm in round_metrics:
            logger.info("  Round %d: %d/%d clients survived (selected=%d)",
                        rm["round"], rm["surviving_clients"],
                        rm["total_clients"], rm["selected_clients"])

    logger.info("\n🎯 Next steps:")
    logger.info("  1. Start the API:   uvicorn halo.api.app:app --reload")
    logger.info("  2. Open dashboard:  streamlit run src/halo/dashboard/app.py")


def _generate_synthetic_data(cfg) -> "pd.DataFrame":
    """Generate synthetic IDS data for testing when real datasets aren't available."""
    import numpy as np
    import pandas as pd

    logger = logging.getLogger("halo.runner")
    logger.info("Generating synthetic dataset …")

    rng = np.random.default_rng(42)
    n_samples = 10_000
    n_features = cfg.data.num_features

    # Generate features
    features = rng.standard_normal((n_samples, n_features)).astype(np.float32)

    # Generate labels (imbalanced: 70% benign, 30% attacks)
    attack_types = [
        "BENIGN", "Bot", "DDoS", "DoS GoldenEye", "DoS Hulk",
        "DoS Slowhttptest", "DoS slowloris", "FTP-Patator",
        "Heartbleed", "Infiltration", "PortScan", "SSH-Patator",
        "Web Attack - Brute Force", "Web Attack - SQL Injection",
        "Web Attack - XSS",
    ]

    # 70% benign
    labels = np.array(["BENIGN"] * int(n_samples * 0.7))
    remaining = n_samples - len(labels)
    attack_labels = rng.choice(attack_types[1:], size=remaining)
    labels = np.concatenate([labels, attack_labels])
    rng.shuffle(labels)

    # Make attack traffic slightly different
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    encoded = le.fit_transform(labels)

    for i, label in enumerate(labels):
        if label != "BENIGN":
            features[i] += rng.normal(2.0, 0.5, n_features)  # shift distribution

    # Build DataFrame
    col_names = [f"feature_{j}" for j in range(n_features)]
    df = pd.DataFrame(features, columns=col_names)
    df["label"] = encoded
    df["label_original"] = labels

    logger.info("Synthetic data: %d samples, %d features, %d classes",
                n_samples, n_features, len(attack_types))

    return df


if __name__ == "__main__":
    main()
