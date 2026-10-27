#!/usr/bin/env python3
"""Pool the P1 original set (20 cameras) and extension set (15 cameras) into papers/p1/data/pooled/,
same layout as the original (human/, v2/, v3/, baselines/), so every scorer and figure script runs on it
unchanged. Derived data: regenerate, don't edit.

Usage: python p1_pool.py [DATA_DIR]
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "papers", "p1", "data")
MODELS = ["qwen3", "gemma3", "minicpm"]
PAIRS = [("human/audit.jsonl", "v2b/human/audit.jsonl"), ("human/labels.jsonl", "v2b/human/labels.jsonl")]
PAIRS += [(f"v2/results_{m}.jsonl", f"v2b/short/results_{m}.jsonl") for m in MODELS]
PAIRS += [(f"v3/results_{m}.jsonl", f"v2b/defs/results_{m}.jsonl") for m in MODELS]
PAIRS += [(f"baselines/baselines_{m}.jsonl", f"v2b/baselines/baselines_{m}.jsonl") for m in MODELS]

for orig, ext in PAIRS:
    out = os.path.join(DATA, "pooled", orig)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        for src in (orig, ext):
            text = open(os.path.join(DATA, src)).read()
            fh.write(text if text.endswith("\n") else text + "\n")
    print(out, sum(1 for _ in open(out)))
