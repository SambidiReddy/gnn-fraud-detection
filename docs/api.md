# Scoring API

## Endpoints
- `POST /score-account`
  - Body: `{ "account_id": "A123", "neighbors": [...optional...] }`
  - Returns: `{ "risk": 0.91, "top_factors": [...], "subgraph": {...} }`

- `POST /score-transaction`
  - Body: `{ "src_account": "A123", "dst_merchant": "M9", "amount": 58.4, "features": {...} }`
  - Returns: `{ "risk": 0.37, "top_factors": [...], "notes": "threshold at 0.32 for 80% recall" }`

Model checkpoint path and thresholds are configured via env or `configs/serve.yaml`.
