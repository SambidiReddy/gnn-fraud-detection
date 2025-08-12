# Architecture

```mermaid
flowchart TD
  A[Raw Data (synthetic/AMLSim/PaySim)] --> B[Validation & Feature Engineering]
  B --> C[Graph Builder (hetero/homo)]
  C --> D[PyG Data Object (.pt)]
  D --> E[Trainer (Hydra configs)]
  E --> F[Checkpoints + Metrics]
  F --> G[Explainability (GNNExplainer, Captum)]
  F --> H[Scoring API (FastAPI)]
```

**Layers**
- **Data**: scripts generate or load datasets; `builders.py` converts into PyG `Data`/`HeteroData`.
- **Model**: `src/models` contains GraphSAGE/GAT and R-GCN skeleton.
- **Training**: `src/training/train.py` with early stopping and PR-AUC-first metrics.
- **Explainability**: `src/explain` utilities produce subgraph rationales and attributions.
- **Serving**: `src/serve/app.py` provides `/score-account` and `/score-transaction`.
