#!/usr/bin/env python3
"""P1 natural-failure set: run each model on the real degraded frames (glare, low detail) under the forced
schema (C/base), the five-field abstain schema (incident boolean) and the six-field abstain schema
(incident in {true, false, not_visible}). Same prompts and runtime as the main grid; P1_RUBRIC=1 for definitions.

Also used for the incident-verification frames (RUN_GLOB="V*.jpg"; neutral names, kind "verify").

Usage: OLLAMA_URL=... CIVIC_MODEL=... [P1_RUBRIC=1] [RUN_GLOB=...] python p1_natural_run.py OUT_JSONL FRAMES_DIR
"""
import os, sys, json, glob, base64
_argv, sys.argv = sys.argv, sys.argv[:1]  # p1_harness parses argv at import time
import p1_harness as H
sys.argv = _argv

_schema = H.schema


def six_field(abstain):
    s = _schema(abstain)
    s["properties"]["incident"] = {"enum": [True, False, H.ABSTAIN]}
    return s


VARIANTS = [("base", False, _schema), ("five_field", True, _schema), ("six_field", True, six_field)]


def main():
    out, d = sys.argv[1], sys.argv[2]
    done = set()
    if os.path.exists(out):
        done = {(r["code"], r["schema"]) for r in map(json.loads, open(out))}
    paths = sorted(glob.glob(os.path.join(d, os.environ.get("RUN_GLOB", "*_*.jpg"))))
    print(f"{len(paths)} images, model {H.MODEL}, rubric {H.USE_RUBRIC}", flush=True)
    for p in paths:
        name = os.path.basename(p)[:-4]
        code, _, kind = name.rpartition("_") if "_" in name else (name, "", "verify")
        b64 = base64.b64encode(open(p, "rb").read()).decode()
        for label, abst, fn in VARIANTS:
            if (code, label) in done:
                continue
            H.schema = fn  # H.call resolves schema() at call time
            r = H.call(b64, "C", abst)
            with open(out, "a") as fh:
                fh.write(json.dumps({"code": code, "degrade": kind, "condition": "C", "abstain": abst,
                                     "schema": label, **r}) + "\n")
    H.schema = _schema
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
