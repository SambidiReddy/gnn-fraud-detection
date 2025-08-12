#!/usr/bin/env bash
# Fetch AMLSim dataset (synthetic anti-money laundering transactions)
# AMLSim repo: https://github.com/IBM/AMLSim
# We'll pull a release ZIP and extract minimal CSVs

set -e

OUT_DIR="data/raw/amlsim"
mkdir -p "$OUT_DIR"

echo "[INFO] Downloading AMLSim synthetic dataset..."
curl -L https://github.com/IBM/AMLSim/releases/download/v1.0/amlsim_data.zip -o "$OUT_DIR/amlsim.zip"

echo "[INFO] Extracting..."
unzip -o "$OUT_DIR/amlsim.zip" -d "$OUT_DIR"

echo "[INFO] Done. Data in $OUT_DIR"
