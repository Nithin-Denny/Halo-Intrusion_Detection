# HALO

HALO is a privacy-preserving network intrusion detection system. Organizations train a shared threat model together without sharing raw traffic: each peer trains locally and exchanges only model weight deltas with the others, with no central server.

> **Status:** early development. The aggregation code works in unit tests, and the data cleaning and split run on the real dataset. The plan is in [spec.md](spec.md).

## Progress

| Feature | Status |
|---|---|
| F08: FedSVD correction of late updates, with version history | Done and unit tested (task 1.6) |
| F09: Krum rejection of poisoned updates | Done and unit tested (task 1.6) |
| Update buffer that decides when a round starts | Done and unit tested (task 2.6, part A) |
| Running aggregation inside the peer loop | Waiting for the peer loop (task 2.6, part B) |
| F01: data cleaning and 5-tuple-aware split | Runs on the real dataset; `feature_schema.json` and reading settings from `config.yaml` wait for `common.py` (task 1.3) |
| Everything else | Not started |

## How it will work

1. Each peer runs an LSTM that classifies known attacks and an Autoencoder that flags unusual traffic. Their outputs are fused into one risk score and a severity.
2. Peers exchange weight deltas directly. Each peer rejects poisoned updates with Krum and corrects stale ones with FedSVD.
3. Every alert includes its top 3 features and a plain-language explanation.
4. Alerts and peer health appear on a Streamlit dashboard, and High alerts go to a mock SIEM.

Traffic is replayed from the CIC-IDS2017 dataset, not captured live.

## Setup

You need Windows and Python 3.14. From the repo root:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
.\.venv\Scripts\Activate.ps1
```

The script creates `.venv` and installs the dependencies. It does not yet add the firewall rule or create the HTTPS certificates.

### Dataset

HALO uses the CIC-IDS2017 **GeneratedLabelledFlows** CSVs (not `MachineLearningCSV`, which has no IPs or timestamps). The dataset is never committed (spec rule 8), so each laptop downloads it once:

1. Download `GeneratedLabelledFlows.zip` (271 MB) from the [team Google Drive folder](https://drive.google.com/drive/folders/1-ksy6rw5NH6UnNN7XCklNDmI6K0yW0jZ?usp=sharing) into your Downloads folder.
2. From the repo root, check the download and extract the 8 CSVs into `data/raw/`:

   ```powershell
   (Get-FileHash "$HOME\Downloads\GeneratedLabelledFlows.zip" -Algorithm SHA256).Hash
   # must print 7BDBEF286F8893F31C6DB12105FA097FA5C2DCC6733179037A08129D150EA27A
   New-Item -ItemType Directory -Force data\raw | Out-Null
   tar -xf "$HOME\Downloads\GeneratedLabelledFlows.zip" -C data\raw --strip-components 1
   ```

   Use `tar`, not `Expand-Archive`: the folder inside the zip ends in a space, which makes `Expand-Archive` fail. Don't open and save the CSVs in Excel, which changes timestamps and truncates long files.

The original source is the [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html). Cite it in any report: I. Sharafaldin, A. H. Lashkari and A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization", ICISSP 2018.

## Layout

| Path | Contents |
|---|---|
| `halo/` | Application code, one file per area of work |
| `tests/` | pytest files |
| `notebooks/` | Colab notebooks for baselines, sweeps and pruning |
| `reference/` | Reference material |
| `config.yaml` | All settings; `null` means not chosen yet |
| `DECISIONS.md` | Decision log |
| `spec.md` | Design, coding rules and task list |

`data/`, `certs/`, `logs/` and `results/` are created at run time and are never committed.

## Development

Work on one task per branch. Before each merge, run:

```powershell
black .
ruff check .
python -m pytest
```

## Team

| Member | Area |
|---|---|
| Ashly T K | Data and explainability |
| Nithin Denny | Hybrid model |
| Gautham Menon | P2P infrastructure and API |
| Divya Jayadevan | Robust aggregation and dashboard |
