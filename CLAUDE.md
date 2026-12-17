# CLAUDE.md

Read spec.md before any task. Follow its coding rules and work only on the task you are given.

HALO is a network intrusion detection system trained by peer-to-peer asynchronous federated learning, with no central server. Only `halo/aggregation.py` is implemented so far; the other modules hold only docstrings.

## Where things are

- `spec.md`: design, schemas (section 4), algorithms (5), coding rules (6), tasks (7)
- `DECISIONS.md`: decisions D1–D9 and all deviations from the spec
- `config.yaml`: every setting; `null` means not chosen yet
- `halo/`: one file per area of work, each with one main owner (named in its docstring)

## Commands

Use Python 3.14 from `.venv`, and run from the repo root.

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1   # create .venv, install dependencies
python -m pytest                                       # all tests
python -m pytest tests/test_aggregation.py             # one file
black .
ruff check .
```

Use `python -m pytest`, not bare `pytest`: the package is not installed, so only the `-m` form can import `halo`.

## Easy to get wrong

- Do not treat an open decision as settled. If a task depends on one, ask; do not choose a value silently.
- Do not add files or folders beyond section 3, including `__init__.py`. `halo` works as a namespace package.
- Raw flows never cross the network and are never logged outside `data/`.
- Flower is only for partitioning and an optional single-machine baseline, never for the P2P layer.
- In `aggregate()`, Krum runs first, then FedSVD. Keep the zero-drift guard.
- Schemas live only in `halo/common.py`. After the Week 1 freeze, a change needs a `schema_version` bump and an entry in `DECISIONS.md`.
- Laptops have 8 GB RAM and no GPU. GPU work goes in `notebooks/` for Colab.
- One task per branch. Start commit messages with the feature ID, for example `F08: add FedSVD projection`.
