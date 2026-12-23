"""Tests for halo/data.py, on synthetic flows only.

Covers cleaning, the 5-tuple split and the P2P scaler (F01 part 1).
Planned: valid partitions and F01b determinism (same score vectors give the
same list and hash).
"""

import gzip

import numpy as np
import pandas as pd
import pytest

from halo import data

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}
SEED = 7
PM_BEFORE_HOUR = 8


def make_raw(rows: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Build raw flows with the same quirks as the real CSV files."""
    rng = np.random.default_rng(seed)
    clients = np.array([f"10.0.0.{i}" for i in range(20)])
    client = clients[rng.integers(0, 20, rows)]
    port = rng.integers(1024, 1074, rows)
    reply = rng.random(rows) < 0.5  # same connection, seen from the other end
    labels = ["BENIGN", "DDoS", "Web Attack \x96 XSS"]
    return pd.DataFrame(
        {
            "Flow ID": [f"flow-{i}" for i in range(rows)],
            " Source IP": np.where(reply, "10.0.1.1", client),
            " Source Port": np.where(reply, 80, port),
            " Destination IP": np.where(reply, client, "10.0.1.1"),
            " Destination Port": np.where(reply, port, 80),
            " Protocol": 6,
            " Timestamp": "7/7/2017 3:30",
            " Flow Duration": rng.integers(0, 10**8, rows),
            "Flow Bytes/s": rng.random(rows) * 1e6,
            " Bwd PSH Flags": 0,
            " Label": rng.choice(labels, rows, p=[0.8, 0.15, 0.05]),
        }
    )


@pytest.fixture
def clean() -> pd.DataFrame:
    return data.clean_flows(make_raw(), PM_BEFORE_HOUR)


def connections(flows: pd.DataFrame) -> set:
    """Direction-free 5-tuples, worked out independently of halo.data."""
    return {
        (frozenset([(a, b), (c, d)]), p)
        for a, b, c, d, p in zip(
            flows["Source IP"],
            flows["Source Port"],
            flows["Destination IP"],
            flows["Destination Port"],
            flows["Protocol"],
            strict=True,
        )
    }


def test_clean_drops_bad_rows_and_duplicates():
    raw = make_raw(10)
    raw.loc[0, "Flow Bytes/s"] = np.inf
    raw.loc[1, "Flow Bytes/s"] = np.nan
    empty = pd.DataFrame(np.nan, index=range(3), columns=raw.columns)
    raw = pd.concat([raw, raw.iloc[[5]], empty.astype(object)], ignore_index=True)

    flows = data.clean_flows(raw, PM_BEFORE_HOUR)

    features = flows[data.feature_columns(flows)]
    assert flows["Flow ID"].tolist() == [f"flow-{i}" for i in range(2, 10)]
    assert np.isfinite(features.to_numpy()).all()
    assert (features.dtypes == "float32").all()


def test_clean_rejects_files_without_identifiers():
    with pytest.raises(ValueError, match="GeneratedLabelledFlows"):
        data.clean_flows(make_raw(5).drop(columns=" Source IP"), PM_BEFORE_HOUR)


def test_identifiers_are_never_features(clean):
    features = data.feature_columns(clean)
    assert not {*data.IDENTIFIER_COLUMNS, "Label", "label"} & set(features)


def test_timestamps_are_day_first_with_afternoon_restored():
    raw = pd.Series(["03/07/2017 08:55:58", "4/7/2017 12:10", "7/7/2017 3:30"])
    parsed = data.parse_timestamps(raw, PM_BEFORE_HOUR)
    expected = ["2017-07-03 08:55:58", "2017-07-04 12:10", "2017-07-07 15:30"]
    assert parsed.tolist() == [pd.Timestamp(value) for value in expected]


def test_bad_timestamp_raises():
    with pytest.raises(ValueError, match="could not be parsed"):
        data.parse_timestamps(pd.Series(["not a time"]), PM_BEFORE_HOUR)


def test_labels_are_normalized_and_mapped(clean):
    expected = {"BENIGN": 0, "DDoS": 1, "Web Attack - XSS": 2}
    assert data.build_label_map(clean["Label"]) == expected


def test_both_directions_share_a_group(clean):
    groups = data.five_tuple_groups(clean)
    assert len(np.unique(groups)) == len(connections(clean))


def test_no_five_tuple_in_two_splits(clean):
    splits = data.assign_splits(clean, RATIOS, SEED)
    train, val, test = (connections(clean[splits == s]) for s in data.SPLITS)
    assert train and val and test
    assert not (train & val or train & test or val & test)


def test_split_follows_ratios_and_seed(clean):
    splits = data.assign_splits(clean, RATIOS, SEED)
    for split, ratio in RATIOS.items():
        assert (splits == split).mean() == pytest.approx(ratio, abs=0.03)
    assert (splits == data.assign_splits(clean, RATIOS, SEED)).all()
    assert (splits != data.assign_splits(clean, RATIOS, SEED + 1)).any()


def test_split_warns_when_a_label_cannot_reach_every_split(clean, caplog):
    single = clean.iloc[[0]].assign(Label="Heartbleed", **{"Source IP": "10.9.9.9"})
    flows = pd.concat([clean, single], ignore_index=True)
    splits = data.assign_splits(flows, RATIOS, SEED)
    assert splits[-1] == "train"
    assert "'Heartbleed' has no flows in: val, test" in caplog.text


def test_split_rejects_bad_ratios(clean):
    with pytest.raises(ValueError, match="sum to 1"):
        data.assign_splits(clean, {"train": 0.7, "val": 0.2, "test": 0.2}, SEED)


def test_pooled_scaler_matches_direct_calculation(clean):
    features = ["Flow Duration", "Flow Bytes/s"]
    shards = [clean.iloc[:100], clean.iloc[100:900], clean.iloc[900:]]
    stats = [data.compute_feature_stats(shard, features) for shard in shards]

    mean, scale = data.pool_feature_stats(stats, features)

    values = clean[features].to_numpy(dtype="float64")
    np.testing.assert_allclose(mean, values.mean(axis=0), rtol=1e-9)
    np.testing.assert_allclose(scale, values.std(axis=0), rtol=1e-9)
    assert data.pool_feature_stats(stats[::-1], features) == (mean, scale)

    scaled = data.apply_scaler(clean, features, mean, scale)[features]
    assert (scaled.dtypes == "float32").all()
    np.testing.assert_allclose(scaled.mean(), 0, atol=1e-4)
    np.testing.assert_allclose(scaled.std(ddof=0), 1, atol=1e-4)


def test_constant_feature_gets_scale_one():
    stats = data.compute_feature_stats(pd.DataFrame({"x": [0.1] * 1000}), ["x"])
    assert data.pool_feature_stats([stats, stats], ["x"])[1] == [1.0]


def test_prepare_dataset_end_to_end(tmp_path):
    raw_dir, processed_dir = tmp_path / "raw", tmp_path / "processed"
    raw_dir.mkdir()
    raw = make_raw()
    raw.loc[0, "Flow Bytes/s"] = np.inf
    raw[:1000].to_csv(raw_dir / "a.csv", index=False, encoding="latin-1")
    raw[1000:].to_csv(raw_dir / "b.csv", index=False, encoding="latin-1")

    features, label_map = data.prepare_dataset(
        raw_dir, processed_dir, RATIOS, SEED, PM_BEFORE_HOUR
    )

    parts = [pd.read_parquet(processed_dir / f"{s}.parquet") for s in data.SPLITS]
    flows = pd.concat(parts)
    assert len(flows) == 1999
    assert features == ["Flow Duration", "Flow Bytes/s"]
    assert np.isfinite(flows[features].to_numpy()).all()
    assert set(flows["label"]) == set(label_map.values()) == {0, 1, 2}
    assert set(flows.columns) == {*data.IDENTIFIER_COLUMNS, *features, "label"}


def test_missing_dataset_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="No CSV files"):
        data.load_flows(tmp_path, PM_BEFORE_HOUR)


def test_gzipped_csvs_load_like_plain_ones(tmp_path):
    plain_dir, gzip_dir = tmp_path / "plain", tmp_path / "gzip"
    plain_dir.mkdir()
    gzip_dir.mkdir()
    raw = make_raw(200)
    raw.to_csv(plain_dir / "a.csv", index=False, encoding="latin-1")
    with gzip.open(gzip_dir / "a.csv.gz", "wt", encoding="latin-1", newline="") as f:
        raw.to_csv(f, index=False)

    plain = data.load_flows(plain_dir, PM_BEFORE_HOUR)
    gzipped = data.load_flows(gzip_dir, PM_BEFORE_HOUR)

    pd.testing.assert_frame_equal(plain, gzipped)


def test_raw_files_are_sorted_by_name_whatever_the_form(tmp_path):
    for name in ["b.csv", "a.csv.gz", "c.csv.gz"]:
        (tmp_path / name).touch()
    found = [path.name for path in data.find_raw_files(tmp_path)]
    assert found == ["a.csv.gz", "b.csv", "c.csv.gz"]


def test_plain_and_gzipped_copy_together_raises(tmp_path):
    (tmp_path / "a.csv").touch()
    (tmp_path / "a.csv.gz").touch()
    with pytest.raises(ValueError, match="both a plain and a gzipped copy"):
        data.find_raw_files(tmp_path)
