#!/usr/bin/env python3
"""P1 numbers not produced by p1_v4_analysis.py / p1_natural_analysis.py: Table 1, agreement statistics,
controls, free-text incident values, darkened-daytime lighting, snow.

Usage: python p1_extra_numbers.py [DATA_DIR] [OUT_JSON] [A] [B]
"""
import os, sys, json
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "papers", "p1", "data")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(DATA, "extra_numbers.json")
A = sys.argv[3] if len(sys.argv) > 3 else "auditor_A"
B = sys.argv[4] if len(sys.argv) > 4 else "auditor_B"
MODELS = ["qwen3", "gemma3", "minicpm"]
F = ["congestion_level", "incident", "severity", "weather", "lighting", "vehicle_count"]
NV = "not_visible"
CONG2 = {"none": "free", "light": "free", "moderate": "congested", "heavy": "congested"}


def jl(p):
    return [json.loads(l) for l in open(os.path.join(DATA, p))]


def nv(v):
    return v == NV or v == [NV]


def latest(rows, who, key=lambda r: r["frame"]):
    d = {}
    for r in rows:
        if r["who"] == who:
            d[key(r)] = r
    return d


def kappa(pairs):
    n = len(pairs); po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
    return round(100 * po, 2), (round((po - pe) / (1 - pe), 3) if pe < 1 else None)


def round_of(code, r2):
    return 2 if code.rsplit("-", 1)[0] in r2 else 1


def main():
    R = {}
    audit, labels = jl("pooled/human/audit.jsonl"), jl("pooled/human/labels.jsonl")
    au_a = latest(audit, A, key=lambda r: (r["code"], r["kind"]))
    au_b = latest(audit, B, key=lambda r: (r["code"], r["kind"]))
    r2 = {c.rsplit("-", 1)[0] for c, _ in au_b}
    # Table 1: share of degraded frames the primary auditor marked not_visible, per degradation and field
    R["table1"] = {k: {f: round(100 * sum(nv(r["labels"].get(f)) for (c, kk), r in au_a.items() if kk == k)
                                / sum(1 for (c, kk) in au_a if kk == k), 2) for f in F}
                   for k in ("dark", "blur", "occlude")}
    # auditor pair: hidden/visible agreement on shared degraded frames, overall and per field
    keys = sorted(set(au_a) & set(au_b))
    pairs = {f: [(nv(au_a[k]["labels"].get(f)), nv(au_b[k]["labels"].get(f))) for k in keys] for f in F}
    R["auditors"] = {"frames": len(keys), "overall": kappa([p for f in F for p in pairs[f]]),
                     **{f: kappa(pairs[f]) for f in F}}
    # test-retest: first pass (anon) vs primary auditor's final pass
    first = latest(audit, "auditor_A_firstpass")
    fin = latest(audit, A)
    tr = [(nv(first[x]["labels"].get(f)), nv(fin[x]["labels"].get(f))) for x in set(first) & set(fin) for f in F]
    R["test_retest"] = {"frames": len(set(first) & set(fin)), "agreement": kappa(tr)[0]}
    # annotators on clean frames
    la, lb = latest(labels, A), latest(labels, B)
    sh = sorted(set(la) & set(lb))
    lab = lambda x, w, f: (la if w == A else lb)[x]["labels"].get(f)
    R["annotators"] = {"frames": len(sh),
                       "lighting": kappa([(lab(x, A, "lighting"), lab(x, B, "lighting")) for x in sh]),
                       "incident": kappa([(lab(x, A, "incident"), lab(x, B, "incident")) for x in sh]),
                       "severity": kappa([(lab(x, A, "severity"), lab(x, B, "severity")) for x in sh]),
                       "incident_disagreements": dict(Counter((lab(x, A, "incident"), lab(x, B, "incident")) for x in sh
                                                              if lab(x, A, "incident") != lab(x, B, "incident")).items()) if False else
                       {f"{a}|{b}": n for (a, b), n in Counter((lab(x, A, "incident"), lab(x, B, "incident")) for x in sh
                                                              if lab(x, A, "incident") != lab(x, B, "incident")).items()}}
    for rnd in (1, 2):
        xs = [x for x in sh if round_of(x[:-4], r2) == rnd]
        R["annotators"][f"congestion_4level_round{rnd}"] = kappa([(lab(x, A, "congestion_level"), lab(x, B, "congestion_level")) for x in xs])
    R["annotators"]["congestion_2level"] = kappa([(CONG2.get(lab(x, A, "congestion_level"), lab(x, A, "congestion_level")),
                                                   CONG2.get(lab(x, B, "congestion_level"), lab(x, B, "congestion_level"))) for x in sh])
    # representation control: identical records, mixed vs all-string six-field schema
    same = tot = 0
    for p in ("short", "defs"):
        for m in MODELS:
            a = {(r["code"], r["degrade"]): r["obs"] for r in jl(f"v4rerun/{m}_{p}.jsonl")}
            b = {(r["code"], r["degrade"]): r["obs"] for r in jl(f"v4rerun/{m}_{p}_str.jsonl")}
            tot += len(a); same += sum(a[k] == b.get(k) for k in a)
    R["representation_control"] = {"identical_records": same, "records": tot}
    # field-order control: Qwen, short prompt, declines of answerable clean instances of the other five fields
    sys.argv = [sys.argv[0], os.path.join(DATA, "pooled")]
    sys.path.insert(0, HERE)
    import p1_v4_analysis as V
    FX = [f for f in F if f != "incident"]
    R["field_order_control"] = {p: V.rates(V.decisions_rows(V.load_variant("qwen3", p, "inclast")), V.aud[V.A], FX)["answerable_refused"]
                                for p in ("short", "defs")}
    # free-text abstain condition: incident values written
    R["free_text_incident"] = {}
    for p, v in (("short", "pooled/v2"), ("defs", "pooled/v3")):
        for m in MODELS:
            c = Counter(str(r["obs"].get("incident")) for r in jl(f"{v}/results_{m}.jsonl")
                        if r["condition"] == "U" and r["abstain"] and r.get("obs") and "incident" in r["obs"])
            R["free_text_incident"][f"{m}_{p}"] = {"not_visible": c.get(NV, 0), "none": c.get("none", 0), "reads_with_incident": sum(c.values())}
    # darkened daytime frames: models' lighting (forced) and auditors' lighting
    R["darkened_day_lighting"] = {}
    for p, v in (("short", "pooled/v2"), ("defs", "pooled/v3")):
        for m in MODELS:
            R["darkened_day_lighting"][f"{m}_{p}"] = dict(Counter(r["obs"].get("lighting") for r in jl(f"{v}/results_{m}.jsonl")
                                                                  if r["condition"] == "C" and not r["abstain"] and r.get("obs")
                                                                  and r["degrade"] == "dark" and r["code"].endswith("-d")))
    for who, au in (("auditor_A", au_a), ("auditor_B", au_b)):
        for rnd in (1, 2):
            c = Counter(r["labels"].get("lighting") for (code, k), r in au.items()
                        if k == "dark" and code.endswith("-d") and round_of(code, r2) == rnd)
            if c:
                R["darkened_day_lighting"][f"{who}_round{rnd}"] = {str(k): v for k, v in c.items()}
    # snow on clean daytime frames (forced)
    R["snow_clean_day"] = {f"{m}_{p}": sum("snow" in str(r["obs"].get("weather")) for r in jl(f"{v}/results_{m}.jsonl")
                                           if r["condition"] == "C" and not r["abstain"] and r.get("obs")
                                           and r["degrade"] == "none" and r["code"].endswith("-d"))
                           for p, v in (("short", "pooled/v2"), ("defs", "pooled/v3")) for m in MODELS}
    json.dump(R, open(OUT, "w"), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
