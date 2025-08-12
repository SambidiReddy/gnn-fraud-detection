# GNN Fraud Detection (Bank/Fintech-Grade)

**End-to-end, production-style fraud detection platform using Graph Neural Networks (GNN).**
- Node & edge classification (accounts / transactions)
- Heterogeneous graph support (accounts, devices, merchants, IPs, cards)
- Imbalanced learning, PR-AUC-first evaluation
- Explainability with subgraph rationales (GNNExplainer) and attributions
- FastAPI scoring API with cost-sensitive thresholds
- Fully reproducible with configs, scripts, and tests
- 100% free and open-source

> This repository ships with a **synthetic graph generator** for instant, no-dependency data.
> You can later plug in AMLSim/PaySim/IEEE-CIS via provided converters (see `docs/data_model.md`).

---

## Quickstart

### 1) Environment
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **Install torch-geometric correctly** (varies by CUDA/OS/torch version). See official instructions:
> https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html

### 2) Generate Synthetic Data
```bash
python scripts/generate_synthetic_graph.py --out data/raw/synth_v1 --n_accounts 5000 --fraud_ratio 0.01
python scripts/build_graph.py --in_dir data/raw/synth_v1 --out_pt data/processed/graph.pt
```

### 3) Train a GNN (GraphSAGE node classifier)
```bash
python src/training/train.py dataset.path=data/processed/graph.pt model.name=sage train.max_epochs=25
```

### 4) Evaluate
```bash
python src/training/evaluate.py checkpoint=artifacts/best.ckpt dataset.path=data/processed/graph.pt
```

### 5) Serve API (optional)
```bash
uvicorn src.serve.app:app --reload
```

---

## Project Structure

```
gnn-fraud-detection/
  ├─ README.md
  ├─ LICENSE
  ├─ docs/
  ├─ diagrams/
  ├─ data/
  ├─ scripts/
  ├─ src/
  ├─ tests/
  ├─ requirements.txt
  └─ .gitignore
```

See `docs/architecture.md`, `docs/data_model.md`, and `docs/api.md` for details.

---

## Key Features
- **Graph Construction:** accounts, merchants, devices, IPs; transaction edges with temporal features.
- **Models:** GraphSAGE (default), GAT, and placeholder R-GCN for hetero support.
- **Imbalance Handling:** weighted BCE/Focal loss, threshold tuning for business targets.
- **Explainability:** GNNExplainer + feature attributions per case.
- **Metrics:** AUROC, Average Precision, Precision@K, Recall@K, lift.
- **Reproducibility:** Hydra configs, Optuna HPO (optional), MLflow logging.

---

## License
MIT — see `LICENSE`.
