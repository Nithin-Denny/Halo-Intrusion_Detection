"""Data pipeline and traffic replay.

F01: clean, split and window the CIC-IDS2017 flows.
F01b: P2P scaler statistics and feature selection.
F02: Dirichlet partitions, one shard per peer.
F06: replay flows at a configurable rate.

Tasks: 1.3, 2.1, 2.2, 2.2b, 3.6. Owner: Ashly.
"""

import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Facts about the GeneratedLabelledFlows files, not settings.
SOURCE_IP = "Source IP"
SOURCE_PORT = "Source Port"
DESTINATION_IP = "Destination IP"
DESTINATION_PORT = "Destination Port"
PROTOCOL = "Protocol"
TIMESTAMP = "Timestamp"
RAW_LABEL = "Label"
LABEL = "label"
BENIGN = "BENIGN"
IDENTIFIER_COLUMNS = (
    "Flow ID",
    SOURCE_IP,
    SOURCE_PORT,
    DESTINATION_IP,
    DESTINATION_PORT,
    TIMESTAMP,
)
SPLITS = ("train", "val", "test")
_ENCODING = "cp1252"
_TIMESTAMP_FORMATS = ("%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M")
_PORT_RANGE = 1 << 16

# Per feature: (count, sum, sum of squares), as in FeatureScoreMessage.stats.
FeatureStats = dict[str, tuple[int, float, float]]


def feature_columns(flows: pd.DataFrame) -> list[str]:
    """Return the model feature columns: everything but identifiers and label."""
    excluded = {*IDENTIFIER_COLUMNS, RAW_LABEL, LABEL}
    return [column for column in flows.columns if column not in excluded]


def parse_timestamps(raw: pd.Series, pm_before_hour: int) -> pd.Series:
    """Parse day-first timestamps and restore the missing AM/PM marker.

    The files use a 12-hour clock without AM/PM. Capture ran in working hours
    only, so an hour below ``pm_before_hour`` is an afternoon hour.
    """
    text = raw.astype("str").str.strip()
    parsed = pd.to_datetime(text, format=_TIMESTAMP_FORMATS[0], errors="coerce")
    for fmt in _TIMESTAMP_FORMATS[1:]:
        parsed = parsed.fillna(pd.to_datetime(text, format=fmt, errors="coerce"))
    if parsed.isna().any():
        raise ValueError(f"{int(parsed.isna().sum())} timestamps could not be parsed")
    afternoon = parsed.dt.hour < pm_before_hour
    return parsed + pd.to_timedelta(afternoon.astype("int64") * 12, unit="h")


def clean_flows(raw: pd.DataFrame, pm_before_hour: int) -> pd.DataFrame:
    """Clean one raw file: tidy names and labels, drop NaN/Inf and duplicates.

    Features come back as float32. Constant columns are kept, because a column
    can be constant in one file and not in another.
    """
    flows = raw.rename(columns=str.strip)
    missing = {*IDENTIFIER_COLUMNS, PROTOCOL, RAW_LABEL} - set(flows.columns)
    if missing:
        raise ValueError(
            f"Missing columns {sorted(missing)}. "
            "Use the GeneratedLabelledFlows CSVs, not MachineLearningCSV."
        )
    rows_read = len(flows)
    # One file ends in many thousands of empty rows.
    flows = flows.dropna(subset=[RAW_LABEL, *IDENTIFIER_COLUMNS])
    features = feature_columns(flows)
    numeric = flows[features].apply(pd.to_numeric, errors="coerce")
    flows = pd.concat([flows[[*IDENTIFIER_COLUMNS, RAW_LABEL]], numeric], axis=1)
    flows = flows.drop_duplicates()
    rows_unique = len(flows)

    flows = flows.astype(dict.fromkeys(features, "float32"))
    flows = flows[np.isfinite(flows[features].to_numpy()).all(axis=1)]
    flows = flows.reset_index(drop=True)

    flows[[SOURCE_PORT, DESTINATION_PORT]] = flows[
        [SOURCE_PORT, DESTINATION_PORT]
    ].astype("int32")
    flows[TIMESTAMP] = parse_timestamps(flows[TIMESTAMP], pm_before_hour)
    # The dash in "Web Attack - XSS" is a non-ASCII byte that varies by release.
    flows[RAW_LABEL] = (
        flows[RAW_LABEL]
        .str.strip()
        .str.replace(r"\s*[^\x00-\x7F]+\s*", " - ", regex=True)
    )
    logger.info(
        "Cleaned %d rows: dropped %d empty or duplicate, %d with NaN/Inf",
        rows_read,
        rows_read - rows_unique,
        rows_unique - len(flows),
    )
    return flows


def find_raw_files(raw_dir: Path) -> list[Path]:
    """Return the CSV files under ``raw_dir``, plain or gzipped, sorted by name.

    Raises an error if a file is there both plain and gzipped, because loading
    both would count every flow twice.
    """
    paths: dict[str, list[Path]] = {}
    for path in [*raw_dir.rglob("*.csv"), *raw_dir.rglob("*.csv.gz")]:
        paths.setdefault(path.name.removesuffix(".gz"), []).append(path)
    if not paths:
        raise FileNotFoundError(f"No CSV files found under {raw_dir}")
    twice = sorted(name for name, found in paths.items() if len(found) > 1)
    if twice:
        raise ValueError(
            f"Found both a plain and a gzipped copy of {twice}. Keep one of them."
        )
    return [paths[name][0] for name in sorted(paths)]


def load_flows(raw_dir: Path, pm_before_hour: int) -> pd.DataFrame:
    """Load and clean every raw CSV under ``raw_dir``, one file at a time."""
    frames = []
    for path in find_raw_files(raw_dir):
        logger.info("Loading %s", path.name)
        raw = pd.read_csv(
            path, encoding=_ENCODING, encoding_errors="replace", low_memory=False
        )
        frames.append(clean_flows(raw, pm_before_hour))
    return pd.concat(frames, ignore_index=True)


def drop_constant_columns(flows: pd.DataFrame) -> pd.DataFrame:
    """Drop feature columns that hold a single value in every row."""
    constant = [c for c in feature_columns(flows) if flows[c].nunique() <= 1]
    logger.info("Dropped %d constant columns: %s", len(constant), constant)
    return flows.drop(columns=constant)


def build_label_map(labels: pd.Series) -> dict[str, int]:
    """Map BENIGN to 0 and the attack labels to 1, 2, ... in sorted order."""
    attacks = sorted(set(labels.unique()) - {BENIGN})
    return {name: code for code, name in enumerate([BENIGN, *attacks])}


def five_tuple_groups(flows: pd.DataFrame) -> np.ndarray:
    """Return one integer per flow that identifies its connection.

    Both directions of a connection get the same number, so that a reply can
    never sit in a different split from the request.
    """
    addresses = pd.concat([flows[SOURCE_IP], flows[DESTINATION_IP]])
    codes = pd.factorize(addresses)[0].astype("int64")
    source = codes[: len(flows)] * _PORT_RANGE + flows[SOURCE_PORT].to_numpy()
    destination = codes[len(flows) :] * _PORT_RANGE + flows[DESTINATION_PORT].to_numpy()
    key = pd.DataFrame(
        {
            "low": np.minimum(source, destination),
            "high": np.maximum(source, destination),
            "protocol": flows[PROTOCOL].to_numpy(),
        }
    )
    return key.groupby(["low", "high", "protocol"]).ngroup().to_numpy()


def assign_splits(
    flows: pd.DataFrame, ratios: Mapping[str, float], seed: int
) -> np.ndarray:
    """Return "train", "val" or "test" per flow, never splitting a 5-tuple.

    Connections are shuffled within each label and dealt out by flow count, so
    each split gets about its share of every label. A connection with several
    labels counts as its rarest one. A label with very few connections cannot
    reach every split; that is logged as a warning.
    """
    if set(ratios) != set(SPLITS) or not math.isclose(sum(ratios.values()), 1.0):
        raise ValueError(f"Split ratios must cover {SPLITS} and sum to 1: {ratios}")
    names = flows[RAW_LABEL].value_counts().sort_index().sort_values(kind="stable")
    rarity = flows[RAW_LABEL].map({name: i for i, name in enumerate(names.index)})
    rows = pd.DataFrame(
        {"group": five_tuple_groups(flows), "stratum": rarity.to_numpy()}
    )
    groups = rows.groupby("group")["stratum"].agg(["min", "size"])
    groups = groups.sample(frac=1, random_state=seed)

    # Use each connection's midpoint on its label's 0-1 line to pick a split.
    by_stratum = groups.groupby("min")["size"]
    position = (by_stratum.cumsum() - groups["size"] / 2) / by_stratum.transform("sum")
    bounds = [ratios["train"], ratios["train"] + ratios["val"]]
    index = pd.Series(
        np.searchsorted(bounds, position.to_numpy(), side="right"), index=groups.index
    )
    splits = np.array(SPLITS)[index.loc[rows["group"]].to_numpy()]

    counts = pd.crosstab(flows[RAW_LABEL].to_numpy(), splits)
    counts = counts.reindex(columns=SPLITS, fill_value=0)
    logger.info("Flows per label and split:\n%s", counts.to_string())
    for label, row in counts.iterrows():
        absent = [split for split in SPLITS if row[split] == 0 and ratios[split] > 0]
        if absent:
            logger.warning("Label %r has no flows in: %s", label, ", ".join(absent))
    return splits


def compute_feature_stats(flows: pd.DataFrame, features: Sequence[str]) -> FeatureStats:
    """Return this shard's count, sum and sum of squares for each feature.

    Call it on training rows only. These aggregates are all that a peer shares.
    """
    stats: FeatureStats = {}
    for feature in features:
        values = flows[feature].to_numpy(dtype="float64")
        stats[feature] = (
            len(values),
            float(values.sum()),
            float(np.square(values).sum()),
        )
    return stats


def pool_feature_stats(
    peer_stats: Sequence[FeatureStats], features: Sequence[str]
) -> tuple[list[float], list[float]]:
    """Combine the peers' statistics into the scaler's mean and scale lists.

    The sums are exact, so every peer gets identical values whatever order the
    messages arrive in. A feature without variance gets scale 1.
    """
    means, scales = [], []
    for feature in features:
        counts, sums, squares = zip(
            *(stats[feature] for stats in peer_stats), strict=True
        )
        total = sum(counts)
        if total == 0:
            raise ValueError("Cannot build a scaler from zero rows")
        mean = math.fsum(sums) / total
        mean_square = math.fsum(squares) / total
        variance = mean_square - mean**2
        # Below this, the difference is only floating-point rounding.
        rounding = 100 * np.finfo("float64").eps * mean_square
        means.append(mean)
        scales.append(math.sqrt(variance) if variance > rounding else 1.0)
    return means, scales


def apply_scaler(
    flows: pd.DataFrame,
    features: Sequence[str],
    mean: Sequence[float],
    scale: Sequence[float],
) -> pd.DataFrame:
    """Return a copy of ``flows`` with standardized float32 features."""
    columns = list(features)
    scaled = flows.copy()
    values = flows[columns].to_numpy(dtype="float64")
    scaled[columns] = ((values - np.array(mean)) / np.array(scale)).astype("float32")
    return scaled


def prepare_dataset(
    raw_dir: Path,
    processed_dir: Path,
    ratios: Mapping[str, float],
    seed: int,
    pm_before_hour: int,
) -> tuple[list[str], dict[str, int]]:
    """Clean and split the raw CSVs and write one Parquet file per split.

    The features are left unscaled, because the scaler values are agreed
    between peers later (task 2.2b). Returns the feature columns and label map.
    """
    flows = load_flows(raw_dir, pm_before_hour)
    # Split first: it needs Protocol, which may itself be a constant column.
    splits = assign_splits(flows, ratios, seed)
    flows = drop_constant_columns(flows)
    features = feature_columns(flows)
    label_map = build_label_map(flows[RAW_LABEL])
    flows[LABEL] = flows.pop(RAW_LABEL).map(label_map).astype("int64")

    processed_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        part = flows[splits == split]
        part.to_parquet(processed_dir / f"{split}.parquet", index=False)
        logger.info("Wrote %s: %d flows", split, len(part))
    return features, label_map
