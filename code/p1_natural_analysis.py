#!/usr/bin/env python3
"""P1 numbers outside the controlled grid: deployed-schema placeholders, real camera failures, incident checks.

  placeholders  production logger records on "STREAM NOT AVAILABLE" placeholder images (fixed window)
  natural       52 real glare / low-detail frames: primary audit vs. model outputs under three schemas
  incidents     (only with --incidents; separate study) batch-1 incident verification

Inputs (DATA_DIR = papers/p1/data): natural/placeholder_obs.jsonl, natural/placeholder_meta.json,
natural/p1nat_audit.jsonl, natural/runs/<model>_<prompt>.jsonl, data/incident_study/batch1_*.json[l]

Usage: python p1_natural_analysis.py [DATA_DIR] [OUT_JSON] [AUDITOR]
"""
import os, sys, json
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "papers", "p1", "data")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(DATA, "natural_analysis.json")
AUDITOR = sys.argv[3] if len(sys.argv) > 3 else "auditor_A"
MODELS, PROMPTS = ["qwen3", "gemma3", "minicpm"], ["short", "defs"]
F = ["congestion_level", "incident", "severity", "weather", "lighting", "vehicle_count"]
ABSENCE = {"congestion_level": "none", "incident": False, "severity": "none", "vehicle_count": "0"}
NV = "not_visible"


def jl(p):
    return [json.loads(l) for l in open(os.path.join(DATA, p))]


def nv(v):
    return v == NV or v == [NV]


def pct(a, b):
    return round(100 * a / b, 1) if b else None


def placeholders():
    meta = json.load(open(os.path.join(DATA, "natural", "placeholder_meta.json")))
    rows = [r for r in jl("natural/placeholder_obs.jsonl")]
    ob = [r["observation"] for r in rows if r.get("observation")]
    return {"window": [meta["first"], meta["last"]], "logged_frames": meta["logged_frames"],
            "placeholder_frames": len(rows), "cameras": len({r["code"] for r in rows}), "with_observation": len(ob),
            **{f: dict(Counter(str(o.get(f)) for o in ob)) for f in ("incident", "severity", "congestion_level", "weather")},
            "summaries": dict(Counter(o.get("scene_summary", "") for o in ob).most_common(3))}


def natural():
    audit = {}
    for r in jl("natural/p1nat_audit.jsonl"):
        if r["who"] == AUDITOR:
            audit[r["frame"][:-4]] = r["labels"]  # last write wins
    hidden = {c: {f for f in F if nv(l.get(f))} for c, l in audit.items()}
    out = {"frames": len(audit), "kinds": dict(Counter(c.rsplit("_", 1)[1] for c in audit)),
           "undeterminable": sum(len(v) for v in hidden.values()), "field_instances": len(F) * len(audit),
           "undeterminable_by_field": dict(Counter(f for v in hidden.values() for f in v)),
           "undeterminable_by_kind": {k: sum(len(hidden[c]) for c in hidden if c.endswith(k)) for k in ("glare", "lowdetail")},
           "models": {}}
    for p in PROMPTS:
        for m in MODELS:
            rows = jl(f"natural/runs/{m}_{p}.jsonl")
            res = {}
            for sch in ("base", "five_field", "six_field"):
                ha = hn = dv = dn = e4 = n4 = inc_dec = n = 0
                for r in rows:
                    key = f"{r['code']}_{r['degrade']}"
                    if r["schema"] != sch or key not in hidden or not r.get("obs"):
                        continue
                    n += 1; inc_dec += nv(r["obs"].get("incident"))
                    for f in F:
                        v = r["obs"].get(f)
                        if f in hidden[key]:
                            hn += 1; ha += f in r["obs"] and not nv(v)
                            if sch == "base" and f in ABSENCE:
                                n4 += 1; e4 += v == ABSENCE[f]
                        else:
                            dn += 1; dv += nv(v)
                res[sch] = {"reads": n, "undeterminable_answered": pct(ha, hn), "n_undeterminable": hn,
                            "determinable_declined": pct(dv, dn), "n_determinable": dn,
                            "incident_declined": f"{inc_dec}/{n}"}
                if sch == "base":
                    res[sch]["absence_share_4fields"] = pct(e4, n4); res[sch]["n_4fields"] = n4
            out["models"][f"{m}_{p}"] = res
    return out


def incidents():
    key = json.load(open(os.path.join(HERE, "..", "data", "incident_study", "batch1_key.json")))
    ans = {}
    for r in [json.loads(l) for l in open(os.path.join(HERE, "..", "data", "incident_study", "batch1_answers.jsonl"))]:
        if r["who"] == AUDITOR:
            ans[r["frame"]] = r["labels"]["incident_visible"]
    table = {role: dict(Counter(ans[f] for f in ans if key[f]["role"] == role)) for role in ("incident", "control")}
    by_kind = {}
    for f, k in key.items():
        if k["role"] == "incident" and f in ans:
            d = by_kind.setdefault(k["kind"], [0, 0]); d[1] += 1; d[0] += ans[f] == "yes"
    d = sorted(k["distance_km"] for f, k in key.items() if k["role"] == "incident")
    return {"events": len({k["event_id"] for k in key.values()}), "images": len(key), "answered": len(ans),
            "table": table, "visible_by_kind": {k: f"{v[0]}/{v[1]}" for k, v in by_kind.items()},
            "median_distance_km": d[len(d) // 2]}


def main():
    R = {"placeholders": placeholders(), "natural": natural()}
    # incident verification moved to the incident-dataset study; incidents() kept for that work
    if "--incidents" in sys.argv:
        R["incidents_batch1"] = incidents()
    json.dump(R, open(OUT, "w"), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
