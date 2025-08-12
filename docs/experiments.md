# Experiments

- **Baselines**: XGBoost w/ engineered graph stats vs. GraphSAGE
- **Targets**: Maximize Average Precision; report Recall@TopK
- **Ablations**: remove device/ip nodes; homogeneous vs. heterogeneous
- **HPO (Optuna)**: hidden_dim, layers, dropout, lr, class_weight
