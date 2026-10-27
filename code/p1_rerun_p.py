#!/usr/bin/env python3
"""P1: rerun the prompted-JSON abstention condition (P/abstain) with not_visible listed among the allowed values
(P1_P_ABST_FIX=1 in p1_harness.prompt). Identical images, model settings, and unconstrained decoding otherwise.

Usage: OLLAMA_URL=... CIVIC_MODEL=... [P1_RUBRIC=1] P1_P_ABST_FIX=1 python p1_rerun_p.py OUT_JSONL FRAMES_DIR [...]
"""
import os, sys, json, glob, base64
_argv, sys.argv = sys.argv, sys.argv[:1]
import p1_harness as H
sys.argv = _argv
assert H.P_ABST_FIX, "set P1_P_ABST_FIX=1"


def main():
    out, dirs = sys.argv[1], sys.argv[2:]
    done = {(r["code"], r["degrade"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    paths = sorted(p for d in dirs for k in H.DEGRADES for p in glob.glob(os.path.join(d, f"*_{k}.jpg")))
    print(f"{len(paths)} images, {len(done)} done, model {H.MODEL}, rubric {H.USE_RUBRIC}", flush=True)
    for p in paths:
        code, kind = os.path.basename(p)[:-4].rsplit("_", 1)
        if (code, kind) in done:
            continue
        r = H.call(base64.b64encode(open(p, "rb").read()).decode(), "P", True)
        with open(out, "a") as fh:
            fh.write(json.dumps({"code": code, "degrade": kind, "condition": "P", "abstain": True,
                                 "schema": "p_abst_fixed", **r}) + "\n")
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
