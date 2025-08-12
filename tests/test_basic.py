import os, subprocess, sys, pathlib

def test_repo_layout():
    for p in ["README.md", "requirements.txt", "src/training/train.py"]:
        assert os.path.exists(p), f"Missing {p}"
