# Decision log

Records decisions D1–D9 and every deviation from [spec.md](spec.md).

To close a decision, set its status to **Decided** with the date, fill in the outcome, and update `config.yaml` if it holds the value.

## Summary

| ID | Decision | Lock by | Status |
|---|---|---|---|
| D1 | P2P transport | Week 1 (20–26 Dec) | Open |
| D2 | Sequence windowing | Week 1 (20–26 Dec) | Open |
| D3 | Peer count and assumed attackers | Week 1 (20–26 Dec) | Open |
| D4 | Krum buffer policy | Week 2 (27 Dec – 2 Jan) | Open |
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

- **Status:** Open
- **Question:** When does a peer flush its buffer and aggregate?
- **Spec recommendation:** Flush at k = 5 deltas. If T = 30 s passes with fewer than 5, keep waiting, up to a hard cap of 90 s. If still under 5 at the cap, use plain averaging for that round and log `krum_skipped`.
- **Outcome:** –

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
