# HALO: Implementation Spec for Claude Code

> **How to use this file.** Put it in the repo root as `spec.md` and add one line to `CLAUDE.md`: "Read spec.md before any task. Follow its coding rules and work only on the task you are given." Each task in section 7 is sized to be one Claude Code session or one pull request.
>
> **Sources.** The HALO project presentation (HALO (4).pdf), the three plan documents (Feature Catalog, Execution Plan, Review/Risks/Metrics, 10 Dec 2026). Items marked *(inferred)* are not in those documents and are suggestions; change them freely.

---

## 1. Project overview

**HALO** is a privacy-preserving Network Intrusion Detection System built on peer-to-peer asynchronous federated learning. Organizations collaboratively train a threat model without sharing raw traffic (DPDP Act 2023, GDPR). Only model weight deltas leave a machine.

**Core idea**

1. Each peer (one "organization") runs a **hybrid local model**: an **LSTM** classifies known attacks from flow sequences, and an **Autoencoder** trained on benign traffic flags zero-day anomalies by reconstruction error.
2. The two outputs are **fused** into one risk score (0 to 1) and a severity (Low, Medium, High).
3. Peers train locally and exchange version-tagged weight deltas directly with each other. There is **no central server**. Each peer aggregates what it receives with **Krum** (rejects poisoned updates), then **FedSVD** (corrects stale updates from slow peers).
4. Every alert carries an **XAI explanation** (Captum Integrated Gradients, AE per-feature error, SHAP) rendered as a plain-language sentence.
5. Alerts and federation health flow through a **FastAPI** backend to a **Streamlit** Threat Intelligence Hub and a mock **SIEM webhook**.

**Team and workstreams**

| Member | Workstream | Features |
|---|---|---|
| Ashly T K | Data and explainability | F01, F02, F06, F10, docs |
| Nithin Denny | Hybrid model | F03, F04, F05, F14 (F15 in buffer) |
| Gautham Menon | P2P infrastructure and API | F07, F11, F13 (F16 in buffer) |
| Divya Jayadevan | Robust aggregation and dashboard | F08, F09, F12, F14, docs (F16 in buffer) |

**Constraints**

- Budget: 0. Platform: **Windows** laptops (4 physical machines, 8 GB RAM assumed). Heavy training, sweeps and pruning masks run on Google Colab.

**Scope for v1.0**

| In (Must/Should) | Buffer window | Later | Not this cycle |
|---|---|---|---|
| F01–F12, F14, F13 | F15 pruning, then F16 SAC | F17 ToN-IoT, F18 raw-byte input | F19 real SIEM, F20 live packet capture |

Traffic is **replayed** from CIC-IDS2017 rows, not captured live.

---

## 2. Tech stack

| Layer | Choice | Notes |
|---|---|---|
| Language | Python 3.14 | One venv per laptop |
| Deep learning | PyTorch (CPU on laptops, GPU on Colab) | LSTM + Autoencoder |
| Data | pandas, pyarrow (Parquet), NumPy, scikit-learn | Scaler fit on train only |
| Partitioning | `flwr-datasets` `DirichletPartitioner` | Flower is used **only** for partitioning and an optional single-machine baseline. Its server/client runtime is central, so it is not used for the P2P layer. |
| Aggregation maths | NumPy / SciPy | Custom Krum and FedSVD |
| P2P transport | FastAPI + uvicorn (server side), httpx (client side), HTTPS with self-signed certs | Decision D1 recommends REST over gRPC |
| Backend API | FastAPI + Pydantic v2 | Alerts, telemetry, peers, model metadata, webhooks |
| XAI | Captum (Integrated Gradients), SHAP | SHAP on demand with a small background set |
| Dashboard | Streamlit | Polls the FastAPI backend |
| Testing | pytest | Run before every merge |
| Datasets | CIC-IDS2017 GeneratedLabelledFlows CSVs (primary); ToN-IoT later | GeneratedLabelledFlows keeps Flow ID, IPs and timestamps, needed for the 5-tuple split and sequences |
| Buffer-window only | PyTorch pruning utilities (custom zero-shot structured pruning), SAC additive secret sharing | F15, F16 |

---

## 3. Folder structure

The layout is kept flat on purpose: **one Python file per area of work**, and each file has one main owner, so four people rarely edit the same file. The package name `halo` comes from the plan (`python -m halo.selftest`); the rest of the layout is *(inferred)*. Split a file only if it grows past about 500 lines.

```
halo/
├── CLAUDE.md
├── spec.md            
├── README.md            
├── DECISIONS.md         # decision log D1–D9 and any change to this spec
├── requirements.txt     
├── config.yaml          # every setting: paths, seeds, peers, model, FL, thresholds
├── setup.ps1            # one-time Windows setup: venv, firewall rule, HTTPS certs
├── reference/
├── halo/
│   ├── common.py        # shared Pydantic schemas (section 4), config loader, seeding
│   ├── data.py          # F01 clean/split/window, F02 partitions, F06 replay      (Ashly)
│   ├── xai.py           # F10 attributions + plain-language sentence             (Ashly)
│   ├── model.py         # F03 LSTM, F04 Autoencoder, F05 fusion, train, predict  (Nithin)
│   ├── evaluate.py      # F14 experiments, metrics, result CSVs and plots        (Nithin + Divya)
│   ├── aggregation.py   # F08 FedSVD, F09 Krum, version history, aggregate()     (Divya)
│   ├── dashboard.py     # F12 Streamlit Threat Intelligence Hub                  (Divya)
│   ├── peer.py          # F07 peer service, async loop, attacker mode            (Gautham)
│   ├── api.py           # F11 backend API + webhook dispatch                     (Gautham)
│   ├── mock_siem.py     # F13 stand-in SIEM that receives alerts                 (Gautham)
│   └── selftest.py      # quick check that a laptop is set up correctly
├── tests/
│   ├── test_data.py         # leakage, no NaN/Inf, partitions, F01b determinism
│   ├── test_model.py        # predict() shape, state_dict round-trip
│   ├── test_aggregation.py  # FedSVD maths, Krum outlier test
│   └── test_common.py       # schema validation
└── notebooks/           # Colab notebooks: baselines, sweeps, pruning (F15)
```

Created at run time and git-ignored (not part of the code): `data/` (processed Parquet, peer shards), `certs/`, `logs/`, `results/`. The one exception is `data/raw/`, which holds the 8 CIC-IDS2017 GeneratedLabelledFlows CSVs, gzipped (`*.csv.gz`) and committed, so a fresh clone has the dataset (rule 8).

## 4. Data models

There is **no database** in the plan. State lives in files (Parquet, JSON, `.pt`) and in memory inside the FastAPI processes. *(Inferred)* The backend keeps alerts and telemetry in bounded in-memory stores and appends every alert to `logs/alerts.jsonl` so that a restart or the report can replay them. Add SQLite only if that proves insufficient, and record it in `DECISIONS.md`.

All network payloads are Pydantic models in `halo/common.py`. Every schema carries `schema_version`. Field names below come from the plan where it gives them; the rest are *(inferred)*.

### 4.1 Feature schema (`data/processed/feature_schema.json`, F01)

```json
{
  "schema_version": "1.0",
  "feature_columns": ["Flow Duration", "Total Fwd Packets", "..."],
  "dropped_columns": ["Flow ID", "Source IP", "Source Port", "Destination IP", "Destination Port", "Timestamp"],
  "scaler": {"type": "standard", "method": "p2p_pooled_stats", "mean": [], "scale": []},
  "label_map": {"BENIGN": 0, "DDoS": 1, "...": 2},
  "window": {"group_by": "Source IP", "length": 10, "order_by": "Timestamp"},
  "held_out_family": "Web Attack",
  "selected_features": ["..."],
  "selection": {"method": "p2p_median_mi", "corr_threshold": 0.95, "k": 20, "hash": "sha256:..."}
}
```

`feature_columns` lists every feature left after cleaning; `selected_features` is the subset the models actually use (set by F01b). The schema **structure** freezes in Week 1; the values of `scaler`, `selected_features` and `selection` are filled in after F01b in Week 2.

**P2P scaler.** The scaler is not fitted on pooled data. Each peer sends, per feature, its local count n, sum Σx and sum of squares Σx² (computed on its own training shard). Every peer combines them identically: mean = ΣΣx / Σn, var = ΣΣx² / Σn − mean². Only these aggregates cross the network, never rows.

Window settings follow decision D2 (recommended: group by source IP, time order, length 10). The held-out family follows D5.

### 4.2 Datasets on disk

| File | Content |
|---|---|
| `data/processed/{train,val,test}.parquet` | float32 scaled features + `label` + identifier columns kept only for splitting/sequencing |
| `data/partitions/alpha_{0.5,100}/peer_XX.parquet` | One shard per peer, fixed seed |
| `data/partitions/alpha_*/class_distribution.csv` | Per-peer class counts (and a heatmap PNG) |

### 4.3 Model update message (`DeltaMessage`, F07)

```python
class DeltaMessage(BaseModel):
    schema_version: str = "1.0"
    peer_id: str                 # e.g. "peer_03"
    base_version: int            # global version the delta was trained from
    n_samples: int               # local samples used
    delta: bytes                 # serialized state_dict difference (torch.save → bytes)
    sent_at: datetime
```

Only this message and telemetry cross the network. Raw flows never do.

### 4.4 Global model state (per peer, in memory)

```python
class GlobalState:
    version: int
    weights: dict[str, torch.Tensor]
    history: RingBuffer[(version, flat_weights)]   # for FedSVD drift Δω
    buffer: list[DeltaMessage]                     # flushed per D4: k=5 deltas or T=30 s
```

### 4.5 Detection result (`FusedResult`, F05)

```python
class FusedResult(BaseModel):
    risk_score: float            # 0–1
    severity: Literal["Low", "Medium", "High"]
    lstm_class: str
    lstm_prob: float
    ae_error: float              # normalized reconstruction error
```

### 4.6 Alert (`Alert`, F10/F11)

```python
class FeatureContribution(BaseModel):
    feature: str
    contribution: float          # signed

class Alert(BaseModel):
    schema_version: str = "1.0"
    alert_id: UUID
    peer_id: str
    timestamp: datetime
    result: FusedResult
    top_features: list[FeatureContribution]   # exactly 3
    explanation: str                          # one plain-language sentence
    model_version: int
```

### 4.7 Peer telemetry (`PeerTelemetry`, F07/F12)

```python
class PeerTelemetry(BaseModel):
    peer_id: str
    status: Literal["online", "offline"]
    model_version: int
    staleness: int               # versions behind the newest seen
    last_heartbeat: datetime
    krum_rejections: list[str]   # sender peer_ids rejected in the last aggregation
    val_accuracy: float | None
    val_loss: float | None
```

### 4.8 Experiment result row (F14)

`results/<experiment>.csv` columns: `experiment, setting, seed, accuracy, macro_f1, detection_rate, fpr, notes`, plus one PNG plot per experiment.

### 4.9 API endpoints (F11)

| Method | Path | Body / returns |
|---|---|---|
| POST | `/alerts` | `Alert` → stored, High alerts dispatched to webhook |
| GET | `/alerts?severity=&peer_id=&since=` | `list[Alert]` |
| POST | `/telemetry` | `PeerTelemetry` |
| GET | `/peers` | `list[PeerTelemetry]` |
| GET | `/model/meta` | per-peer version, accuracy/loss history |

Peer service (each peer process, F07): `GET /health`, `POST /delta` (`DeltaMessage`), `GET /model` (current global weights for rejoin resync), `POST /feature-scores` (`FeatureScoreMessage`, F01b).

### 4.10 Feature agreement message (`FeatureScoreMessage`, F01b)

```python
class FeatureScoreMessage(BaseModel):
    schema_version: str = "1.0"
    peer_id: str
    scores: dict[str, float]               # local mutual-information score per feature
    stats: dict[str, tuple[int, float, float]]  # per feature: (n, sum, sum_sq) for the P2P scaler
    selection_hash: str | None = None      # sent in the confirmation round
```

---

## 5. Key algorithms (reference for implementers)
**Krum (F09).** For n buffered deltas and f assumed attackers, score each delta by the sum of squared Euclidean distances to its n−f−2 nearest neighbours. Keep the n − f lowest-scored deltas (4 of 5 when f = 1) and reject the other f. Ties break by peer ID. f deltas are therefore rejected every round, even with no attacker: the same peer being rejected repeatedly is a warning sign to investigate, because it can be an attacker or an honest peer with unusual data. Krum needs n ≥ 2f+3 deltas **in the buffer at the moment `aggregate()` runs**, not just 2f+3 peers in the network. The system runs **8 peers (2 per laptop), f = 1** (decision D3), so the buffer must hold **n ≥ 5** deltas. Buffer policy (D4): flush at k = 5 deltas. If the T = 30 s timeout fires with fewer than 5, keep waiting until 5 arrive (hard cap 90 s). If it is still under 5 at the cap, skip Krum for that round, log a `krum_skipped` warning, shrink every delta larger than the (lower) median size to that size, and average (FedSVD correction still applies). The size limit stops oversized deltas only, not reversed ones. Log each rejected sender with its size and direction compared with the kept deltas, to help tell the two apart. The buffer holds at most one delta per peer, the newest, so that one attacker cannot send several similar deltas that vouch for each other. A peer's own delta goes into its buffer like any other and counts towards k. The clock starts at the first delta of a round. Unusable deltas (see below) are refused on arrival, so they never count towards k. With k = 5 and f = 1 the 30 s timeout has no effect; it matters only if k is raised above 2f+3, when a round then starts at T if at least 2f+3 deltas are there.

**FedSVD (F08).** For a delta Δw_k trained from version v, compute the global drift Δω = ω_now − ω_v from the version history. Remove the component of Δw_k parallel to Δω and apply only the orthogonal part o_k with step η: ω ← ω + η·o_k, where o_k = Δw_k − (⟨Δw_k, Δω⟩ / ‖Δω‖²)·Δω.

**Zero-drift guard:** if ‖Δω‖ < 1e-12 (the delta is fresh, v = now), set o_k = Δw_k. Never divide by ‖Δω‖ without this check. Order inside `aggregate()`: Krum first, then FedSVD. **Known tradeoff:** Krum runs first so that an attacker can't hide by spoofing an old `base_version`. The cost is that a very stale honest straggler can look like an outlier and get rejected before FedSVD can correct it. Log every rejection with its staleness (now − v). If honest peers are rejected often, lower the maximum allowed staleness and record the change in DECISIONS.md.

**Combining deltas (F08/F09).** Correct every delta Krum kept against the same current weights ω_now, take their equal-weight mean, and apply it once: ω ← ω + η·mean(o_k). The version goes up by 1. `n_samples` is only logged, never used as a weight, because a peer could lie about it to gain influence.

**`aggregate()` interface.** `aggregation.py` works on an internal `Update(peer_id, base_version, vector, n_samples)` with flat NumPy vectors. `peer.py` converts each `DeltaMessage` into an `Update`. `aggregate()` returns the new weights and a report (used, rejected, dropped, invalid and ahead peers), and the caller adds the new version to the history.

**Deltas that cannot be used as they are.** These are checked before Krum:

- Too old (now − v > `max_staleness`, or v is no longer in the history): drop it and log `stale_dropped`. The history must hold `max_staleness` + 1 versions, because it includes the current one.
- Newer than ours (v > now): we are behind. Treat the delta as fresh, log `peer_ahead` and list the sender in the report.
- Negative version, NaN/Inf values or wrong size: reject it and log `invalid_update`.

**Open: resync when behind.** `aggregate()` only reports peers that claim a newer version. Never replace our weights with one peer's `/model` just because it claims one: a malicious peer could use that to bypass Krum. The safe rule must be agreed before task 2.5.

**XAI (F10).** Captum IG for the LSTM path (fast, live). SHAP on demand or in the background with a small background set. IG and SHAP attributions are **signed** (positive = pushes toward attack, negative = pushes toward benign). For the AE path, use the **signed residual r_i = x_i − x̂_i**. Rank features by |r_i| and keep the sign to show direction. A positive sign means the feature was higher than normal, and a negative sign means it was lower. For the AE, the sign means above or below normal, **not** toward attack. The sentence template words it that way, for example "Flow duration was much higher than normal". The top 3 features go into the sentence template, tagged with their source (`lstm` or `ae`).

**Zero-shot structured pruning (F15, buffer window).** Step 1, data-free: compute one structured mask at initialization on Colab without any data. Score whole LSTM hidden units and AE neurons with a zero-shot saliency score, for example SynFlow. Step 2, validation on a public proxy: for each sparsity level (0–90% in steps of 10), apply the mask, train the pruned model on a **public CIC-IDS2017 proxy split on Colab** and measure multi-class test accuracy. Keep the highest sparsity with accuracy ≥ 92%. Step 3: freeze that mask and ship it to all peers before FL starts. Client data is never used. The mask is chosen without data, and only the sparsity level is validated on public data.

**Fusion (F05).** Weighted sum of LSTM attack probability and normalized AE error → `risk_score`. The weight and the Low/Medium/High thresholds come from a grid search on the validation set (decision D6) and are stored in config, never hard-coded.

**SAC (F16, buffer window).** Additive secret sharing of each delta across peers so only the average is revealed. It cannot run together with Krum, so it is a separate "private mode" with Krum off (decision D8).

**P2P feature selection (F01b, before round 0).** Peers agree on one shared feature set without pooling data.
1. Each peer cleans its shard (F01 rules), drops one feature from every pair with |corr| > 0.95, and computes `mutual_info_classif` scores on its local training split (stratified sample ≤ 50k rows, `random_state=42`).
2. Each peer broadcasts a `FeatureScoreMessage {peer_id, schema_version, scores: dict[str, float]}` to all peers. Only scores are sent, never flows.
3. Every peer applies the same deterministic rule: per-feature **median** score across all received vectors; candidate set = global top-k ∪ any feature ranked in the local top-10 of ≥ 2 peers (protects rare-attack features under non-IID shards). Ties break alphabetically.
4. k is decided once on Colab, on the public CIC-IDS2017 baseline: try {15, 20, 30, all} and pick the smallest k whose macro-F1 is within 0.5 points of "all" and whose AE recall on the held-out family drops by no more than 2 points. k is stored in config; the P2P step only agrees on *which* k features to keep.
5. Each peer writes `selected_features` and its SHA-256 hash into `feature_schema.json`. Peers exchange hashes; training starts only when all hashes match.
Median aggregation means a single malicious peer cannot force a feature in or out (consistent with Krum, f = 1). Record the final list and k in `DECISIONS.md`.

---

## 6. Coding rules

**General**

1. Python 3.14, type hints on every public function, docstrings on modules and public functions.
2. Format with `black` and lint with `ruff` *(inferred)*. Keep functions small and pure where possible, especially in `aggregation.py` and the fusion code in `model.py`.
3. No hard-coded paths, ports, seeds, thresholds or hyperparameters. Everything comes from `config.yaml`, loaded through `halo/common.py`.
4. Set seeds (Python, NumPy, PyTorch) from config for every run. Every experiment must be reproducible from one config file.

**Contracts**

5. `halo/common.py` is the single source of truth for every payload. Do not change a schema after the Week 1 freeze without bumping `schema_version` and noting it in `DECISIONS.md`.
6. Models expose one `predict()` interface and serialize through `state_dict` only.

**Privacy and security**

7. Raw flow data must never be sent over the network or logged outside `data/`. Only `DeltaMessage`, telemetry and alerts cross process boundaries.
8. Peer-to-peer traffic uses HTTPS with the self-signed certs in `certs/`. Never commit certs, model weights, results, processed data or peer shards. The only dataset committed is the public CIC-IDS2017 raw CSVs, gzipped in `data/raw/` (see `DECISIONS.md`); never commit them uncompressed or add other datasets without a team decision.

**Windows**

9. Use `pathlib` for all paths. No shell-specific commands in Python. Windows setup lives in `setup.ps1`.
10. Keep memory under 8 GB RAM: float32, Parquet, per-class capping, and each peer loads only its own shard.
11. Laptops run CPU-only PyTorch. Anything that needs a GPU lives in `notebooks/` for Colab and checkpoints to Drive.

**Data correctness**

12. Fit the scaler on train only, using pooled P2P statistics (section 4.1), never pooled data. No 5-tuple may appear in both train and test, enforced by a test.
13. Identifier columns (Flow ID, IPs, ports, timestamp) never enter model features.

**Testing and workflow**

14. Each area has one pytest file under `tests/` (section 3). Required tests: FedSVD maths, Krum outlier selection, data leakage, schema validation, serialization round-trip, feature-selection determinism (same score vectors → same list and hash on every peer).
15. Run `pytest` locally before every merge. Unit tests must pass 100% at release.
16. One task per branch and per pull request. Commit messages name the feature ID (for example `F08: add FedSVD projection`).
17. Use logging (`logging` module), not `print`. Log Krum rejections with sender ID.
18. Record every decision (D1–D9) and any deviation from this spec in `DECISIONS.md`.
19. Keep the flat layout in section 3. Do not add files or folders unless a file passes about 500 lines, and record any new file in `DECISIONS.md`.

---

## 7. Step-by-step task breakdown

Each step lists its owner, feature ID, estimate in person-days (pd) and a "done when" check taken from the acceptance criteria. Owners: A = Ashly, N = Nithin, G = Gautham, D = Divya.

### Week 1 · 20–26 Dec · Foundations and contracts

| # | Task | Owner | Est. | Done when |
|---|---|---|---|---|
| 1.1 | Create repo with the layout in section 3: `CLAUDE.md`, `README.md`, `DECISIONS.md`, `requirements.txt`, `config.yaml`, `setup.ps1`, `.gitignore`, empty `halo/` files | All | 0.25 | Fresh clone installs on all 4 Windows laptops |
| 1.2 | Write `halo/common.py`: feature schema, `DeltaMessage`, state_dict format, `Alert`, config loader | G (lead) | in 1.1 | All four members sign off; schema tests pass |
| 1.3 | F01 part 1: load GeneratedLabelledFlows CSVs, strip column names, drop NaN/Inf, duplicates, constant columns, map labels, scaler code (values set in 2.2b), 5-tuple-aware split | A | 1.5 | Parquet + `feature_schema.json` produced; zero NaN/Inf |
| 1.4 | F03 part 1: LSTM module, training loop, `predict()`; propose windowing (D2) | N | 1.5 | Trains on real samples; 1 epoch on Colab logged |
| 1.5 | F07 part 1: FastAPI peer service (`/health`, `/delta`, `/model`), delta serialization, exchange between 2 processes, then 2 laptops; firewall script; HTTPS certs | G | 1.5 | 2 laptops exchange a delta over the team hotspot |
| 1.6 | F08: FedSVD projection + unit tests. F09: Krum + unit tests. Version ring buffer. `aggregate(updates, history, settings)` interface | D | 1.5 | Parallel → 0, orthogonal unchanged, random within 1e-6; Krum ignores a ×10 outlier among 8 |
| 1.7 | `halo/selftest.py`: imports, config load, schema round-trip, tiny forward pass | G | in 1.1 | Passes on all 4 laptops |

Decisions to lock: D1 (transport), D2 (windowing), D3 (8 peers, f = 1), D9 (team hotspot/router).

### Week 2 · 27 Dec – 2 Jan · Hybrid model and P2P loop

| # | Task | Owner | Est. | Done when |
|---|---|---|---|---|
| 2.1 | F01 part 2: sequence windows per D2, per-class capping, leakage test | A | 1.0 | 5-tuple leakage test passes; class counts reported; runs on 8 GB laptop |
| 2.2 | F02: Dirichlet partitions for 8 peers, α = 0.5 and α = 100, class heatmap | A | 1.0 | Each shard loads on its own; heatmap exported |
| 2.2b | F01b: P2P scaler stats + feature selection (MI scores, median rule, hash agreement); fill `feature_schema.json` values | A | 1.0 | All 8 peers hold identical `selected_features` hash and scaler |
| 2.3 | F03 part 2: centralized LSTM baseline | N | 1.0 | Baseline metrics recorded; ≥ 500 windows/s on CPU |
| 2.4 | F04 part 1: Autoencoder on benign only, threshold from validation percentile | N | 1.0 | Returns per-feature error vector |
| 2.5 | F07 part 2: async loop (train → broadcast with `base_version` → receive → buffer → aggregate), 8 peers on localhost | G | 2.0 | 10+ versions with rising accuracy on every peer |
| 2.6 | F08 integration into peer aggregate step; F09 buffered-Krum policy (D4: k = 5 or T = 30 s) | D | 1.5 | Aggregation runs inside the loop with logs |

Decisions to lock: D4 (Krum buffer), D5 (held-out zero-day family).

### Week 3 · 3–9 Jan · Fusion, robustness, 4 laptops

| # | Task | Owner | Est. | Done when |
|---|---|---|---|---|
| 3.1 | F04 part 2: held-out-family zero-day test | N | 1.0 | Share of held-out attacks flagged is reported |
| 3.2 | F05 part 1: fusion weight + threshold grid search on validation (D6) | N | 1.0 | Fused FPR lower than AE alone at equal or higher detection |
| 3.3 | F07 part 3: deploy 2 peers per laptop on 4 laptops, heartbeat telemetry, drop and rejoin with `/model` resync | G | 1.5 | 20 async versions with no crash; killing a peer doesn't stop others |
| 3.4 | F09: Krum in the P2P step + malicious-peer mode (label flip, scaled noise) | D | 1.0 | Malicious peer rejected ≥ 90% of the time |
| 3.5 | F12 part 1: Streamlit skeleton and layout with mock data | D | 0.5 | Four panels render |
| 3.6 | F06: replay streamer (configurable flows/s, pause/resume) + local inference hook | A | 1.0 | Each window → `FusedResult` within 1 s on CPU |
| 3.7 | F10 part 1: Captum IG on the LSTM | A | 0.5 | Attributions for one window |

Mid-point review Sat 9 Jan: FL model within 5 points of centralized; a Krum rejection visible in logs.

### Week 4 · 10–16 Jan · Detection to alert (MVP)

| # | Task | Owner | Est. | Done when |
|---|---|---|---|---|
| 4.1 | F11: backend with `/alerts`, `/telemetry`, `/peers`, `/model/meta`, Pydantic validation, OpenAPI page | G | 2.0 | Handles 50 alerts/s without dropping |
| 4.2 | F10 part 2: AE per-feature error + SHAP, sentence template, top 3 features in every alert | A | 2.0 | 100% of alerts carry top 3 + sentence; ≤ 1 s per alert |
| 4.3 | F12 part 2: live alerts panel (filter by severity/peer) and peer health panel | D | 1.5 | New alert visible in ≤ 2 s; health shows version, staleness, rejections |
| 4.4 | F05 part 2: wire fusion into F06 replay → POST `/alerts` | N | 1.0 | End-to-end alert from replay |
| 4.5 | F14 part 1: evaluation harness (config, seeds), centralized vs FL, IID vs non-IID | N | 1.0 | CSV + plot per experiment |

MVP acceptance Sat 16 Jan (D7 go/no-go): High alert on the dashboard ≤ 2 s after replay, with explanation, on 4 laptops.

### Week 5 · 17–23 Jan · Evaluation and completion

| # | Task | Owner | Est. | Done when |
|---|---|---|---|---|
| 5.1 | F07: straggler injection (3x latency), reconnect hardening | G | 1.0 | FedSVD ≥ naive async under a straggler |
| 5.2 | F13: mock SIEM listener, 3 retries, delivery logging | G | 1.0 | Every High alert arrives in ≤ 2 s and validates |
| 5.3 | F12 part 3: XAI widget (click alert → bar chart + sentence), convergence plots | D | 1.0 | All four panels live |
| 5.4 | F14: Krum-under-attack and FedSVD-vs-naive experiments | D | 1.0 | Results CSV + plots |
| 5.5 | F14: zero-day held-out experiment, fusion ablation, results tables | N | 1.0 | Every product metric in section 8 has a measured value |
| 5.6 | F10: XAI sanity check (mask top 3 vs random 3), global importance chart | A | 0.5 | Masking top 3 changes risk more than random |
| 5.7 | Docs: architecture and setup guide draft | A | 0.75 | Draft sections in `README.md` |

Feature freeze Sat 23 Jan. No open P1 bugs.

### Week 6 · 24–31 Jan · Hardening and release

| # | Task | Owner | Est. |
|---|---|---|---|
| 6.1 | Bug bash on 4 laptops (24 Jan), fix P1/P2 bugs only, no new features | All | 0.5 each |
| 6.2 | README, Windows setup (venv, firewall, certs, hotspot), as-built diagrams, results report, demo script | A, D | 0.5, 1.25 |
| 6.3 | Three dress rehearsals from a clean clone on different laptops (26, 29, 30 Jan) | All | in 6.1 |
| 6.4 | Tag v1.0, archive weights and results (31 Jan) | G | in 6.1 |

Done when: 3/3 rehearsals clean, fresh-laptop setup ≤ 30 min from the README, v1.0 tag pushed.

### Buffer window · 1–2 Feb

Absorb slippage first, then in order:

1. **F15 pruning** (N): Colab sparsity sweep 0–90% in steps of 10, report accuracy, parameter count and CPU latency; keep the highest sparsity with accuracy ≥ 92%; pruned models train under P2P FL with no peer code changes.
2. **F16 SAC private mode** (G + D, per D8): secure average equals plaintext average within 1e-5; no single peer reconstructs another's delta; overhead per round reported.
3. **F17 ToN-IoT** if time remains.

---

## 8. Success metrics (targets for F14)

| Metric | Target |
|---|---|
| Federated hybrid multi-class accuracy | ≥ 95% |
| Attack detection rate (binary recall) | ≥ 95% |
| False-positive rate | ≤ 2% |
| FL vs centralized accuracy gap | ≤ 3 points |
| Zero-day held-out family flagged | ≥ 70% |
| Accuracy drop with 1 malicious peer of 8 (Krum) | ≤ 2 points, and smaller than plain averaging |
| FedSVD vs naive async with 3x straggler | Higher or equal final accuracy |
| Alert latency, replay to dashboard | ≤ 2 s |
| Alerts with explanation + top 3 features | 100% |
| Raw data leaving a laptop | 0 bytes (payload inspection) |
| Pruning (buffer) | Highest sparsity with accuracy ≥ 92% |

---

## 9. Open items

| Item | Default until answered |
|---|---|
| Dataset replay acceptable instead of live capture? | Replay |
| Does the 92% pruning floor mean multi-class or binary accuracy? | Multi-class on the CIC-IDS2017 test set |
| Team hotspot/router for the 4-laptop LAN? | Phone hotspot (fallback: 8 peers on one laptop over localhost) |
| Persistence beyond in-memory + JSONL? | Not needed unless a problem appears *(inferred)* |