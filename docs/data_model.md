# Data Model

## Nodes
- **account**: rolling txn stats, degree/centrality, velocity features
- **merchant**: risk stats, categories
- **device**: login counts, uniqueness entropy
- **ip**: geo, ASN-like synthetic signals

## Edges
- **transaction** (account→merchant): amount, time-delta, MCC-like code
- **login** (account→device/ip): frequency, recency
- **ownership** (account→card): 1:many mappings

## Labels
- Node-level fraud labels on **account** (rare positives ~1%)
- Optional edge-level labels on **transaction**

## File Layout (synthetic generator)
```
data/raw/synth_v1/
  nodes.csv           # id,type,feat_*
  edges.csv           # src,dst,type,amount,ts,feat_*
  labels.csv          # node_id,is_fraud
```
