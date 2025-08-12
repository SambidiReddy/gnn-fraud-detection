#!/usr/bin/env python
import argparse, os, random, csv, math
import numpy as np

def gen(out_dir, n_accounts=5000, n_merchants=500, fraud_ratio=0.01, seed=42):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    # Node IDs
    accounts = [f"A{i}" for i in range(n_accounts)]
    merchants = [f"M{i}" for i in range(n_merchants)]
    devices = [f"D{i}" for i in range(n_accounts // 3 + 100)]
    ips = [f"I{i}" for i in range(n_accounts // 4 + 100)]
    # Labels (rare fraud on accounts)
    y = rng.binomial(1, fraud_ratio, size=n_accounts)

    # Write nodes
    with open(os.path.join(out_dir, "nodes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id","type","feat_txn_mean","feat_txn_std","feat_deg_hint"])
        for i,a in enumerate(accounts):
            mean = rng.gamma(2.0, 50.0)
            std = rng.gamma(2.0, 10.0)
            deg = rng.integers(1, 20)
            # subtle shift for fraud
            if y[i] == 1:
                mean *= rng.uniform(1.2, 2.0)
                deg += rng.integers(3, 15)
            w.writerow([a,"account", float(mean), float(std), int(deg)])
        for m in merchants:
            w.writerow([m,"merchant", rng.uniform(20,200), rng.uniform(5,50), rng.integers(5,50)])
        for d in devices:
            w.writerow([d,"device", rng.uniform(0,1), rng.uniform(0,1), rng.integers(1,10)])
        for ip in ips:
            w.writerow([ip,"ip", rng.uniform(0,1), rng.uniform(0,1), rng.integers(1,10)])

    # Write labels
    with open(os.path.join(out_dir, "labels.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["node_id","is_fraud"])
        for i,a in enumerate(accounts):
            w.writerow([a, int(y[i])])

    # Edges: transactions A->M with heavier tails for fraud
    with open(os.path.join(out_dir, "edges.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["src","dst","type","amount","ts","feat_is_night","feat_geo_dist"])
        ts = 0
        for i,a in enumerate(accounts):
            k = np.random.poisson(10) + 1
            # fraud accounts transact more and at odd hours
            if y[i] == 1:
                k += np.random.poisson(15)
            for _ in range(k):
                m = random.choice(merchants)
                amount = float(np.random.lognormal(mean=3.5 if y[i]==0 else 4.2, sigma=0.7))
                ts += rng.integers(1, 10)
                night = int(rng.random() < (0.15 if y[i]==0 else 0.35))
                geo = float(rng.gamma(2.0, 100.0 if y[i]==0 else 200.0))
                w.writerow([a, m, "transaction", amount, ts, night, geo])

    print(f"Generated synthetic graph at: {out_dir}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--n_accounts", type=int, default=5000)
    ap.add_argument("--n_merchants", type=int, default=500)
    ap.add_argument("--fraud_ratio", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    gen(args.out, args.n_accounts, args.n_merchants, args.fraud_ratio, args.seed)
