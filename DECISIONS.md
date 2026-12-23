# Decision log

Records decisions D1–D9 and every deviation from [spec.md](spec.md).

To close a decision, set its status to **Decided** with the date, fill in the outcome, and update `config.yaml` if it holds the value.

## Summary

| ID | Decision | Lock by | Status |
|---|---|---|---|
| D1 | P2P transport | Week 1 (20–26 Dec) | Open |
| D2 | Sequence windowing | Week 1 (20–26 Dec) | Open |
| D3 | Peer count and assumed attackers | Week 1 (20–26 Dec) | Open |
| D4 | Krum buffer policy | Week 2 (27 Dec – 2 Jan) | Partly decided: k = 5 |
| D5 | Held-out zero-day family | Week 2 (27 Dec – 2 Jan) | Open |
| D6 | Fusion weight and severity thresholds | Not set in spec; task 3.2 is in Week 3 | Open |
| D7 | MVP go/no-go | 16 Jan | Open |
| D8 | SAC private mode | Not set in spec; F16 is in the buffer window | Open |
| D9 | Network for the 4 laptops | Week 1 (20–26 Dec) | Open |

## Decisions

### D1: P2P transport

- **Status:** Open
- **Question:** REST or gRPC between peers?
- **Spec recommendation:** REST over HTTPS (FastAPI + uvicorn, httpx).
- **Outcome:** –

### D2: Sequence windowing

- **Status:** Open
- **Question:** How are flows grouped, ordered and cut into LSTM windows?
- **Spec recommendation:** Group by source IP, order by time, length 10.
- **Outcome:** –

### D3: Peer count and assumed attackers

- **Status:** Open
- **Question:** How many peers run, and how many attackers (f) does Krum assume?
- **Spec recommendation:** 8 peers (2 per laptop), f = 1. Krum then needs at least 5 deltas in the buffer (n ≥ 2f + 3).
- **Outcome:** –

### D4: Krum buffer policy

- **Status:** Partly decided (2026-12-17)
- **Question:** When does a peer flush its buffer and aggregate?
- **Spec recommendation:** Flush at k = 5 deltas. If T = 30 s passes with fewer than 5, keep waiting, up to a hard cap of 90 s. If still under 5 at the cap, use plain averaging for that round and log `krum_skipped`.
- **Outcome:** k = 5, chosen by Divya and still to be confirmed by the team. The timeout and hard cap are still open.

### D5: Held-out zero-day family

- **Status:** Open
- **Question:** Which attack family is kept out of training for the zero-day test?
- **Spec recommendation:** None stated. The example schema in section 4.1 uses "Web Attack".
- **Outcome:** –

### D6: Fusion weight and severity thresholds

- **Status:** Open
- **Question:** What LSTM/Autoencoder weight and Low/Medium/High thresholds are used?
- **Spec recommendation:** Choose by grid search on the validation set (task 3.2) and store in `config.yaml`.
- **Outcome:** –

### D7: MVP go/no-go

- **Status:** Open
- **Question:** Does the MVP pass acceptance on 16 Jan?
- **Spec criterion:** A High alert, with explanation, reaches the dashboard within 2 s of replay on 4 laptops.
- **Outcome:** –

### D8: SAC private mode

- **Status:** Open
- **Question:** How is secure aggregation (F16) offered, given that it cannot run together with Krum?
- **Spec recommendation:** A separate "private mode" with Krum off.
- **Outcome:** –

### D9: Network for the 4 laptops

- **Status:** Open
- **Question:** Which hotspot or router connects the laptops?
- **Spec recommendation:** Phone hotspot. Fallback: 8 peers on one laptop over localhost.
- **Outcome:** –

## Changes to the spec

| Date | Change | Reason |
|---|---|---|
| 2026-12-15 | Added `.gitkeep` to `notebooks/` and `reference/` | Git does not track empty folders. Delete each one once its folder has a real file. |
| 2026-12-15 | Python 3.14 instead of 3.11 (spec sections 2 and 6) | Already installed on the first laptop, and every pinned package supports it. All laptops must use 3.14. |
| 2026-12-17 | Timeline starts on 20 Dec instead of 10 Dec, and every date moves 10 days later. The 2 Feb deadline stays, so the buffer window shrinks from 12 days to 2 (1–2 Feb) | Later project start. The PDFs in `reference/` still show the original dates. |
| 2026-12-17 | Krum keeps the n − f lowest-scored deltas (4 of 5 when f = 1) | The spec said "delta(s)" without a number. Keeping only one would reject four peers every round. One rejection per round is normal; the same peer rejected repeatedly is a warning sign to investigate: an attacker, or an honest peer with unusual data. |
| 2026-12-17 | Kept deltas are each corrected by FedSVD against the same current weights, averaged with equal weight and applied once. This also applies when Krum is skipped. `n_samples` is only logged | The spec covered a single delta only. Weighting by `n_samples` would let a peer gain influence by lying about it. |
| 2026-12-17 | `aggregate(updates, history, settings)` takes an internal `Update` type from `aggregation.py`, not `DeltaMessage`. `peer.py` converts between them. `DeltaMessage` still belongs in `common.py` (task 1.2) | Keeps `aggregation.py` free of network code and testable with plain arrays. |
| 2026-12-17 | `max_staleness` is 10 and `history_size` is 11. Older deltas are dropped, deltas from a newer version count as fresh, and malformed ones are rejected | The spec did not say what to do when a delta's version is not in the history. The extra slot holds the current version. |
| 2026-12-17 | At most one delta per peer in each aggregation. `aggregate()` raises an error on duplicates; the buffer (task 2.6) keeps each peer's newest | One attacker could otherwise send several similar deltas that look like close neighbours to Krum. |
| 2026-12-17 | **Open, agree before task 2.5:** how a peer that is behind resyncs safely, and whether version numbers match across peers | Copying `/model` from any peer that claims a newer version would bypass Krum. Each peer aggregates on its own, so version 5 on two peers may hold different weights, while FedSVD assumes they match. |
| 2026-12-17 | When Krum is skipped, deltas larger than the median size are shrunk to it before averaging, instead of plain averaging | Without Krum nothing else blocks an oversized delta. It does not stop reversed deltas. |
| 2026-12-17 | Buffer rules the spec left open: a peer's own delta counts towards k, the clock starts at the first delta of a round, and unusable deltas are refused on arrival | A stale delta that counted towards k = 5 would leave only 4 for Krum, which would then be skipped. Gautham to confirm the first rule, because `peer.py` adds the peer's own delta. |
| 2026-12-17 | **Open, agree before task 2.5:** how a peer proves its `peer_id` | Krum and the one-delta-per-peer rule assume a sender cannot use another peer's ID. An attacker who can would replace honest deltas in the buffer. |
| 2026-12-23 | F01: `data/processed/{train,val,test}.parquet` hold **unscaled** float32 features until task 2.2b. Spec section 4.2 calls them scaled | The scaler values come from the peers' pooled statistics (2.2b), which do not exist yet at task 1.3. Each peer will scale its own shard once they do. |
| 2026-12-23 | F01: a 5-tuple counts both directions of a connection as one (A→B and B→A), so a reply never lands in a different split from its request | Stricter than a one-way 5-tuple against leakage. |
| 2026-12-23 | F01: timestamps get their afternoon hour back. The CSVs use a 12-hour clock with no AM/PM; hours below 8 are read as afternoon (`pm_before_hour`, to be added to `config.yaml`) | Checked on all 8 files: hours 8–12 are mornings and 1–5 afternoons, with none at 6–7. Without this, D2's time ordering would be wrong. |
| 2026-12-23 | F01: each web attack keeps its own label (`Web Attack - Brute Force`, `- XSS`, `- Sql Injection`), so the label map has 15 classes. The broken dash in the raw labels becomes " - " | If D5 holds out "Web Attack", all three labels are held out. |
| 2026-12-23 | F01: Heartbleed (11 flows on one connection) is only in train, and Infiltration has 3 test flows | The 5-tuple rule cannot split a single connection. The split logs a warning for any label missing from a split. |
| 2026-12-23 | Rule 8 and section 3: the 8 CIC-IDS2017 GeneratedLabelledFlows CSVs are committed, gzipped, in `data/raw/` (269 MB in all, largest file 68 MB). `.gitignore` lets through only `data/raw/*.csv.gz`; processed data, shards, certs, weights and results stay ignored. The loader reads `.csv` and `.csv.gz` and stops if a file is there in both forms | A fresh clone has the dataset with no download step. Plain CSVs exceed GitHub's 100 MB file limit; gzipped they fit without Git LFS, and the pipeline output is identical. Cost: the repo grows by 269 MB permanently. The dataset is public, so this redistributes it; the README cites the source. Agreed by the team on 2026-12-23. |
