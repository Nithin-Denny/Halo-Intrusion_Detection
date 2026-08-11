"""Data preprocessing for CIC-IDS2017 and UNSW-NB15 datasets.

Handles: CSV loading, deduplication, Inf/NaN cleaning, column
standardization, label encoding, feature normalization, and export
to Parquet for fast downstream consumption.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# CIC-IDS2017 column names (post-CICFlowMeter, common CSV layout)
# ---------------------------------------------------------------------------

# The raw CSV has trailing spaces in some column names — we strip them.
_CIC_LABEL_COL = "Label"
_CIC_DROP_COLS = ["Flow ID", "Source IP", "Destination IP", "Timestamp"]

# Known problematic columns that may contain Inf
_CIC_INF_COLS = ["Flow Bytes/s", "Flow Packets/s"]

# ---------------------------------------------------------------------------
# UNSW-NB15 column names
# ---------------------------------------------------------------------------

_UNSW_LABEL_COL = "label"
_UNSW_ATTACK_CAT_COL = "attack_cat"

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def preprocess_cicids2017(
    input_dir: str | Path,
    output_path: str | Path,
    *,
    max_samples: Optional[int] = None,
) -> Tuple[pd.DataFrame, LabelEncoder, StandardScaler]:
    """Clean and normalise the CIC-IDS2017 dataset.

    Parameters
    ----------
    input_dir : path
        Directory containing the raw MachineLearningCSV files
        (e.g., ``Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv``).
    output_path : path
        Where to save the cleaned Parquet file.
    max_samples : int, optional
        Cap the total number of rows (useful for quick dev iterations).

    Returns
    -------
    df : DataFrame
        Cleaned data.
    label_encoder : LabelEncoder
        Fitted encoder mapping label strings → integers.
    scaler : StandardScaler
        Fitted scaler for the numerical feature columns.
    """
    input_dir = Path(input_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load all CSVs in directory
    # ------------------------------------------------------------------
    csv_files = sorted(input_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {input_dir}")

    logger.info("Found %d CSV files in %s", len(csv_files), input_dir)

    frames = []
    for fp in csv_files:
        logger.info("  Loading %s …", fp.name)
        df = pd.read_csv(fp, encoding="utf-8", low_memory=False)
        # Strip whitespace from column names
        df.columns = df.columns.str.strip()
        frames.append(df)

    df = pd.concat(frames, ignore_index=True)
    logger.info("Raw rows: %s", f"{len(df):,}")

    # ------------------------------------------------------------------
    # 2. Drop metadata columns (IPs, Flow ID, Timestamp)
    # ------------------------------------------------------------------
    cols_to_drop = [c for c in _CIC_DROP_COLS if c in df.columns]
    df.drop(columns=cols_to_drop, inplace=True, errors="ignore")

    # ------------------------------------------------------------------
    # 3. Handle Inf / NaN
    # ------------------------------------------------------------------
    for col in _CIC_INF_COLS:
        if col in df.columns:
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)

    # Drop rows with any remaining NaN (typically < 1 % of data)
    before = len(df)
    df.dropna(inplace=True)
    logger.info("Dropped %d rows with NaN/Inf (%.2f%%)", before - len(df),
                100 * (before - len(df)) / max(before, 1))

    # ------------------------------------------------------------------
    # 4. De-duplicate
    # ------------------------------------------------------------------
    before = len(df)
    df.drop_duplicates(inplace=True)
    logger.info("Dropped %d duplicate rows.", before - len(df))

    # ------------------------------------------------------------------
    # 5. Encode labels
    # ------------------------------------------------------------------
    if _CIC_LABEL_COL not in df.columns:
        raise KeyError(f"Label column '{_CIC_LABEL_COL}' not found in data.")

    # Standardise label strings (strip + title-case)
    df[_CIC_LABEL_COL] = df[_CIC_LABEL_COL].astype(str).str.strip()

    le = LabelEncoder()
    df["label_encoded"] = le.fit_transform(df[_CIC_LABEL_COL])
    logger.info("Label classes (%d): %s", len(le.classes_), list(le.classes_))

    # Keep original label for reference, then drop from numeric features
    label_series = df["label_encoded"]
    label_original = df[_CIC_LABEL_COL]
    df.drop(columns=[_CIC_LABEL_COL, "label_encoded"], inplace=True)

    # ------------------------------------------------------------------
    # 6. Coerce remaining columns to numeric, drop non-numeric leftovers
    # ------------------------------------------------------------------
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.dropna(axis=1, how="all", inplace=True)  # drop fully-NaN columns
    df.dropna(inplace=True)

    # ------------------------------------------------------------------
    # 7. Normalise numerical features
    # ------------------------------------------------------------------
    feature_cols = list(df.columns)
    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols]).astype(np.float32)

    # Re-attach labels
    # Realign indices after drops
    df = df.reset_index(drop=True)
    label_series = label_series.iloc[df.index].reset_index(drop=True)
    label_original = label_original.iloc[df.index].reset_index(drop=True)

    df["label"] = label_series.values
    df["label_original"] = label_original.values

    # ------------------------------------------------------------------
    # 8. Optionally cap sample count
    # ------------------------------------------------------------------
    if max_samples is not None and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
        logger.info("Capped to %d samples.", max_samples)

    # ------------------------------------------------------------------
    # 9. Save
    # ------------------------------------------------------------------
    df.to_parquet(output_path, index=False)
    logger.info("Saved cleaned CIC-IDS2017 → %s  (%s rows, %d feature cols)",
                output_path, f"{len(df):,}", len(feature_cols))

    return df, le, scaler


def preprocess_unsw_nb15(
    input_dir: str | Path,
    output_path: str | Path,
    *,
    max_samples: Optional[int] = None,
) -> Tuple[pd.DataFrame, LabelEncoder, StandardScaler]:
    """Clean and normalise the UNSW-NB15 dataset.

    Parameters
    ----------
    input_dir : path
        Directory containing the raw UNSW-NB15 CSVs
        (e.g., ``UNSW_NB15_training-set.csv``).
    output_path : path
        Where to save the cleaned Parquet file.
    max_samples : int, optional
        Cap total rows.

    Returns
    -------
    df, label_encoder, scaler
    """
    input_dir = Path(input_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load CSVs
    # ------------------------------------------------------------------
    csv_files = sorted(input_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {input_dir}")

    logger.info("Found %d CSV files in %s", len(csv_files), input_dir)

    frames = []
    for fp in csv_files:
        logger.info("  Loading %s …", fp.name)
        df = pd.read_csv(fp, encoding="utf-8", low_memory=False)
        df.columns = df.columns.str.strip()
        frames.append(df)

    df = pd.concat(frames, ignore_index=True)
    logger.info("Raw rows: %s", f"{len(df):,}")

    # ------------------------------------------------------------------
    # 2. Handle labels — use binary label column + attack_cat
    # ------------------------------------------------------------------
    if _UNSW_ATTACK_CAT_COL in df.columns:
        df[_UNSW_ATTACK_CAT_COL] = df[_UNSW_ATTACK_CAT_COL].fillna("Normal").astype(str).str.strip()
        # Use attack_cat for multi-class labelling
        label_col_source = _UNSW_ATTACK_CAT_COL
    elif _UNSW_LABEL_COL in df.columns:
        # Binary label only — map 0 → "Normal", 1 → "Attack"
        df["attack_cat"] = df[_UNSW_LABEL_COL].map({0: "Normal", 1: "Attack"})
        label_col_source = "attack_cat"
    else:
        raise KeyError("Neither 'label' nor 'attack_cat' column found in UNSW-NB15 data.")

    le = LabelEncoder()
    df["label_encoded"] = le.fit_transform(df[label_col_source])
    logger.info("Label classes (%d): %s", len(le.classes_), list(le.classes_))

    label_series = df["label_encoded"]
    label_original = df[label_col_source]

    # ------------------------------------------------------------------
    # 3. Drop non-numeric / identifier columns
    # ------------------------------------------------------------------
    drop_cols = ["id", "srcip", "dstip", "sport", "dsport", "proto", "service",
                 "state", "attack_cat", "label", "label_encoded", "ct_ftp_cmd"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True, errors="ignore")

    # ------------------------------------------------------------------
    # 4. Clean Inf / NaN / duplicates
    # ------------------------------------------------------------------
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    before = len(df)
    df.dropna(inplace=True)
    logger.info("Dropped %d rows with NaN/Inf.", before - len(df))

    before = len(df)
    df.drop_duplicates(inplace=True)
    logger.info("Dropped %d duplicate rows.", before - len(df))

    # ------------------------------------------------------------------
    # 5. Coerce to numeric
    # ------------------------------------------------------------------
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.dropna(axis=1, how="all", inplace=True)
    df.dropna(inplace=True)

    # ------------------------------------------------------------------
    # 6. Normalise
    # ------------------------------------------------------------------
    feature_cols = list(df.columns)
    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols]).astype(np.float32)

    df = df.reset_index(drop=True)
    label_series = label_series.iloc[df.index].reset_index(drop=True)
    label_original = label_original.iloc[df.index].reset_index(drop=True)

    df["label"] = label_series.values
    df["label_original"] = label_original.values

    if max_samples is not None and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
        logger.info("Capped to %d samples.", max_samples)

    # ------------------------------------------------------------------
    # 7. Save
    # ------------------------------------------------------------------
    df.to_parquet(output_path, index=False)
    logger.info("Saved cleaned UNSW-NB15 → %s  (%s rows, %d feature cols)",
                output_path, f"{len(df):,}", len(feature_cols))

    return df, le, scaler
