#!/usr/bin/env python3
"""P1 natural-image sample: draw frames at random (fixed seed) from the logger archive's candidates.

Candidates (from natural_scores.jsonl, the archive scored on 2026-10-10 by p1_natural_mine.py):
  glare      blown-out share (pixels >= 250 on a 320x180 grayscale) > 8%
  lowdetail  Laplacian variance below the archive's 1st percentile
Excluded: frames listed in the P1 manifests' `src` (as used at selection time), the two cameras that film
signs (GDOT-1518, GDOT-1521), frozen frames, and the "STREAM NOT AVAILABLE" placeholder. Per category the
candidates are shuffled (seed 17) and taken in order, at most two per camera and one per camera per day,
stopping at 30; the caps left 24 glare and 28 low-detail frames. Days are in America/New_York time.

Usage: python p1_natural_select.py LOG_DIR OUT_FRAMES_DIR [--dry-run]
"""
import json, os, sys, random, hashlib, shutil, collections, datetime as dt
import numpy as np
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")

random.seed(17)
L, OUT = sys.argv[1], sys.argv[2]
DRY = "--dry-run" in sys.argv
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "papers", "p1", "data")
# exclusion list as built at selection time (round-1 manifest srcs point at copies, so in practice only the
# round-2 frames matched; a later content check found no image shared with the main set)
used = {x["src"].split("/bench/log/")[-1] for p in ("v2/manifest.json", "v2b/manifest.json")
        for x in json.load(open(os.path.join(DATA, p)))}
PH = "80d730e70fd38482428f96547b1986e1"
SKIP = {"GDOT-1518", "GDOT-1521"}
R = [json.loads(l) for l in open(os.path.join(DATA, "natural", "natural_scores.jsonl"))]
p1 = np.percentile([r["sharp"] for r in R], 1)


def ok(r):
    if r["frame"] in used or r["code"] in SKIP or r["frozen"]:
        return False
    return hashlib.md5(open(os.path.join(L, r["frame"]), "rb").read()).hexdigest() != PH


cands = {"glare": [r for r in R if r["glare"] > 0.08 and ok(r)],
         "lowdetail": [r for r in R if r["sharp"] < p1 and ok(r)]}
manifest = []
for kind, rows in cands.items():
    random.shuffle(rows)
    per, days, pick = collections.Counter(), collections.defaultdict(set), []
    for r in rows:
        d = dt.datetime.fromtimestamp(r["ts"], ET).date()  # per-day cap in the cameras' local time
        if per[r["code"]] >= 2 or d in days[r["code"]]:
            continue
        per[r["code"]] += 1; days[r["code"]].add(d); pick.append(r)
        if len(pick) == 30:
            break
    for r in pick:
        name = f"NAT{kind[0].upper()}-{r['code']}-{r['ts']}_{kind}.jpg"
        if not DRY:
            os.makedirs(OUT, exist_ok=True)
            shutil.copy(os.path.join(L, r["frame"]), os.path.join(OUT, name))
        manifest.append({"frame": name, "kind": kind, "code": r["code"], "ts": r["ts"], "src": r["frame"],
                         "mean": r["mean"], "glare": r["glare"], "sharp": r["sharp"], "logger_obs": r["obs"]})
    print(kind, len(cands[kind]), "candidates ->", len(pick), "picked from", len(per), "cameras")
json.dump(manifest, open(os.path.join(os.path.dirname(OUT.rstrip("/")) if not DRY else "/tmp", "manifest_check.json"
                          if DRY else "manifest.json"), "w"), indent=1)
