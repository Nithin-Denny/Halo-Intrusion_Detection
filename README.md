# HALO — Federated Learning Intrusion Detection System

<p align="center">
  <strong>🛡️ Privacy-Preserving Collaborative Threat Detection</strong>
</p>

A federated learning IDS that enables multiple organizations to collaboratively train a shared threat-detection model **without exchanging sensitive raw network traffic**.

## ✨ Key Features

- **Hybrid Detection Model** — LSTM (supervised, temporal patterns) + Autoencoder (unsupervised, anomaly detection)
- **Federated Learning** — Flower-based FL simulation with 4 virtual clients
- **Zero-Shot Pruning** — L₁-norm structured pruning to reduce model footprint
- **Byzantine Robustness** — FedAvg + Krum defence + Agent Selection
- **Staleness Handling** — SVD-based orthogonal projection for async updates
- **Explainable Alerts** — Captum IntegratedGradients → plain-language summaries
- **Real-time Dashboard** — Streamlit with threat feed, alert details, FL health
- **Webhook Alerts** — Slack integration for critical detections

## 🏗 Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    HALO Central Server                          │
│  ┌──────────┐  ┌───────────┐  ┌────────────┐  ┌────────────┐  │
│  │ Global   │  │ Pruning   │  │ FedAvg +   │  │ FastAPI    │  │
│  │ Model    │→ │ Mask Gen  │→ │ Krum +     │→ │ Backend    │  │
│  │ Init     │  │ (Zero-    │  │ Agent Sel  │  │            │  │
│  │          │  │  Shot)    │  │            │  │            │  │
│  └──────────┘  └───────────┘  └────────────┘  └────────────┘  │
│       ↕              ↕              ↕               ↕          │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │              Flower Simulation Runtime                    │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────┬──────────┬──────────┬──────────┬─────────────────────┘
          ↕          ↕          ↕          ↕
    ┌──────────┐┌──────────┐┌──────────┐┌──────────┐
    │ Client 0 ││ Client 1 ││ Client 2 ││ Client 3 │
    │ Local    ││ Local    ││ Local    ││ Local    │
    │ Training ││ Training ││ Training ││ Training │
    │ (Pruned) ││ (Pruned) ││ (Pruned) ││ (Pruned) │
    └──────────┘└──────────┘└──────────┘└──────────┘
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Datasets (Optional)

```bash
python scripts/download_data.py
```

> **Note:** If datasets aren't available, the simulation will generate synthetic data automatically.

### 3. Run FL Simulation

```bash
python scripts/run_simulation.py
```

### 4. Start the API Server

```bash
uvicorn halo.api.app:app --reload
```

### 5. Launch the Dashboard

```bash
streamlit run src/halo/dashboard/app.py
```

## 📁 Project Structure

```
src/halo/
├── config.py                 # YAML → Python dataclass config
├── data/
│   ├── preprocess.py         # CIC-IDS2017 & UNSW-NB15 cleaning
│   ├── partition.py          # Dirichlet non-IID partitioning
│   └── dataset.py            # PyTorch Dataset / DataLoader
├── models/
│   ├── lstm_classifier.py    # Supervised LSTM
│   ├── autoencoder.py        # Unsupervised Autoencoder
│   ├── hybrid.py             # Fused LSTM + AE model
│   └── pruning.py            # Zero-shot L1 structured pruning
├── federated/
│   ├── client.py             # Flower NumPyClient
│   ├── server.py             # Flower ServerApp + simulation
│   ├── strategy.py           # FedAvg + Krum + Agent Selection
│   └── async_handler.py      # Staleness / orthogonal projection
├── explain/
│   ├── explainer.py          # Captum IntegratedGradients
│   └── templates.py          # Feature → plain-language mapping
├── api/
│   ├── app.py                # FastAPI application
│   ├── routes.py             # REST endpoints
│   ├── schemas.py            # Pydantic models
│   └── webhooks.py           # Slack integration
└── dashboard/
    └── app.py                # Streamlit dashboard
```

## 🧪 Testing

```bash
python -m pytest tests/ -v
```

## ⚙️ Configuration

All parameters are centralized in `configs/default.yaml`:

| Section | Key Parameters |
|---------|---------------|
| `data` | `num_features`, `dirichlet_alpha`, split ratios |
| `model.lstm` | `hidden_dim`, `num_layers`, `dropout` |
| `model.autoencoder` | encoder/decoder dims, `bottleneck_dim` |
| `pruning` | `amount` (30%), `norm` (L1) |
| `federation` | `num_clients` (4), `num_rounds` (20), `local_epochs` |
| `aggregation` | `strategy`, `byzantine_threshold`, `agent_selection_factor` |
| `explain` | `engine` (captum), `top_k_features` |

## 📊 Datasets

- **CIC-IDS2017** (Primary) — 78 features, 15 attack classes, ~2.8M flows
- **UNSW-NB15** (Validation) — 49 features, 10 attack categories

## 📜 License

MIT

## Contributors
<a href="https://github.com/Nithin-Denny/Halo-Intrusion_Detection/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=Nithin-Denny/Halo-Intrusion_Detection" />
</a>
