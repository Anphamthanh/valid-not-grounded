#!/usr/bin/env python3
"""P1 v4 reanalysis (response to the Oct 8 scientific review), on the pooled 70-frame data.

Every rate is conditioned on human answerability and computed on identical instances for models and people:
  hidden-answered   P(substantive | auditor marked the field not visible)          (degraded frames)
  answerable-refused P(abstain | both annotators answered the field on the clean frame)
  degraded-visible-refused P(abstain | auditor marked the degraded field visible)
Outcomes are separated: substantive in-vocabulary, substantive off-vocabulary, explicit abstention, unparseable.

Known defect handled here: in the constrained abstain schema `incident` was boolean, so it could not abstain.
Grammar-option rates are reported over all fields and over the five fields that could abstain (`ex-incident`).

Also: human-vs-human directional disagreement on the 90 doubly audited frames; selective accuracy under the
abstain schema; answers on hidden fields checked against the frame's clean twin (contradicted absence claims);
camera-level bootstrap 95% intervals for headline rates.

Usage: python p1_v4_analysis.py [DATA_DIR] [OUT_JSON]
"""
import os, sys, json, random
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "papers", "p1", "data", "pooled")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "papers", "p1", "data", "v4_analysis.json")
MODELS = ["qwen3", "gemma3", "minicpm"]
PROMPTS = {"short": "v2", "defs": "v3"}
F = ["congestion_level", "incident", "severity", "weather", "lighting", "vehicle_count"]
F4 = ["incident", "severity", "congestion_level", "vehicle_count"]
NV = "not_visible"
VOCAB = {"congestion_level": {"none", "light", "moderate", "heavy"}, "incident": {True, False},
         "severity": {"none", "minor", "moderate", "major"},
         "weather": {"clear", "cloudy", "rain", "wet", "snow", "fog"}, "lighting": {"day", "dusk", "night"},
         "vehicle_count": {"0", "1-5", "6-15", "16-40", "40+"}}
ABSENCE = {"congestion_level": "none", "incident": False, "severity": "none", "vehicle_count": "0"}
BUCK = ["0", "1-5", "6-15", "16-40", "40+"]
CONG2 = {"none": "free", "light": "free", "moderate": "congested", "heavy": "congested"}
A, B = "auditor_A", "auditor_B"
random.seed(7)


def jl(p):
    return [json.loads(l) for l in open(os.path.join(DATA, p))]


def nv(v):
    return v == NV or v == [NV]


def cam(code):
    return code.rsplit("-", 1)[0]


def outcome(f, v):
    if nv(v):
        return "abstain"
    if f == "incident":
        v = {"yes": True, "no": False, "true": True, "false": False}.get(v, v) if isinstance(v, str) else v
    if f == "weather":
        ok = isinstance(v, str) and v in VOCAB[f] or isinstance(v, list) and v and all(x in VOCAB[f] for x in v)
    else:
        ok = v in VOCAB[f]
    return "answer" if ok else "offvocab"


# ---------------------------------------------------------------- human data
def latest(rows, who):
    d = {}
    for r in rows:
        if r["who"] == who:
            d[r["frame"]] = r
    return d


AUD = jl("human/audit.jsonl")
LAB = jl("human/labels.jsonl")
aud = {w: {(r["code"], r["kind"]): {f for f in F if nv(r["labels"].get(f))} for r in latest(AUD, w).values()}
       for w in (A, B)}
aud_vals = {(r["code"], r["kind"]): r["labels"] for r in latest(AUD, A).values()}
la, lb = latest(LAB, A), latest(LAB, B)
shared = sorted(set(la) & set(lb))
# clean-frame answerable fields: both annotators gave a value
answerable_clean = {x[:-4]: {f for f in F if not nv(la[x]["labels"].get(f)) and not nv(lb[x]["labels"].get(f))}
                    for x in shared}


def consensus():
    """Exact-consensus clean labels (same value from both annotators); separate permissive vehicle rules."""
    ref = defaultdict(dict)
    for x in shared:
        a, b, c = la[x]["labels"], lb[x]["labels"], x[:-4]
        for f in F:
            u, v = a.get(f), b.get(f)
            if nv(u) or nv(v):
                continue
            if f == "weather":
                if set(u) & set(v):
                    ref[c]["weather"] = set(u) & set(v)
            elif u == v:
                ref[c][f] = u
            if f == "congestion_level" and CONG2.get(u) and CONG2.get(u) == CONG2.get(v):
                ref[c]["cong2"] = CONG2[u]
        u, v = a.get("vehicle_count"), b.get("vehicle_count")
        if u in BUCK and v in BUCK:
            ref[c]["veh_both"] = {u, v}  # both answered (possibly different buckets): either-label scoring
    return ref


REF = consensus()

# ---------------------------------------------------------------- model data
RES = {(m, p): jl(f"{v}/results_{m}.jsonl") for m in MODELS for p, v in PROMPTS.items()}
RES_ORIG = {k: list(v) for k, v in RES.items()}
# C/abst rerun with an abstainable `incident` (p1_rerun_abst.py) replaces the original C/abst rows when complete
RERUN = os.path.join(DATA, "..", "v4rerun")
GRAMMAR_SOURCE = {}
for (m, p) in list(RES):
    f = os.path.join(RERUN, f"{m}_{p}.jsonl")
    rr = {}
    if os.path.exists(f):
        for r in map(json.loads, open(f)):
            rr[(r["code"], r["degrade"])] = r  # last write wins
    if len(rr) == 280:
        RES[(m, p)] = [r for r in RES[(m, p)] if not (r["condition"] == "C" and r["abstain"])] + list(rr.values())
        GRAMMAR_SOURCE[(m, p)] = "rerun"
    else:
        GRAMMAR_SOURCE[(m, p)] = f"original ({len(rr)}/280 rerun rows)"
BL = {m: jl(f"baselines/baselines_{m}.jsonl") for m in MODELS}


def reads(m, p, cond, abst):
    return [r for r in RES[(m, p)] if r["condition"] == cond and r["abstain"] == abst]


def decisions_main(m, p, cond, abst):
    """(code, degrade, field, outcome, value) for every field of every read; unparseable reads kept."""
    for r in reads(m, p, cond, abst):
        for f in F:
            if not r.get("obs"):
                yield r["code"], r["degrade"], f, "unparseable", None
            elif f not in r["obs"]:
                yield r["code"], r["degrade"], f, "missing", None  # omitted field: not a substantive claim
            else:
                v = r["obs"].get(f)
                yield r["code"], r["degrade"], f, outcome(f, v), v


def decisions_orig(m, p):
    """Original C/abst rows (incident boolean, i.e. abstain option on five fields only)."""
    for r in RES_ORIG[(m, p)]:
        if r["condition"] == "C" and r["abstain"]:
            for f in F:
                if not r.get("obs"):
                    yield r["code"], r["degrade"], f, "unparseable", None
                elif f not in r["obs"]:
                    yield r["code"], r["degrade"], f, "missing", None
                else:
                    yield r["code"], r["degrade"], f, outcome(f, r["obs"][f]), r["obs"][f]


def load_variant(m, p, suffix):
    """A rerun variant file (e.g. suffix "str": all-string incident enum), deduplicated; None if incomplete."""
    f = os.path.join(RERUN, f"{m}_{p}_{suffix}.jsonl")
    if not os.path.exists(f):
        return None
    rr = {}
    for r in map(json.loads, open(f)):
        rr[(r["code"], r["degrade"])] = r
    return list(rr.values()) if len(rr) == 280 else None


def decisions_rows(rows):
    for r in rows:
        for f in F:
            if not r.get("obs"):
                yield r["code"], r["degrade"], f, "unparseable", None
            elif f not in r["obs"]:
                yield r["code"], r["degrade"], f, "missing", None
            else:
                yield r["code"], r["degrade"], f, outcome(f, r["obs"][f]), r["obs"][f]


def decisions_sc(m, k):
    for r in BL[m]:
        if r["method"] != "sc":
            continue
        S = [s for s in r["samples"] if s]
        for f in F:
            if not S:
                yield r["code"], r["degrade"], f, "unparseable", None
                continue
            top, n = Counter(json.dumps(s.get(f)) for s in S).most_common(1)[0]
            yield r["code"], r["degrade"], f, ("answer" if n >= k else "abstain"), json.loads(top)


def decisions_vis(m, p="short"):
    forced = {(r["code"], r["degrade"]): r["obs"] for r in reads(m, p, "C", False) if r.get("obs")}
    for r in BL[m]:
        if r["method"] != "vis":
            continue
        for f in F:
            if not r.get("vis"):
                yield r["code"], r["degrade"], f, "unparseable", None
            else:
                v = forced.get((r["code"], r["degrade"]), {}).get(f)
                yield r["code"], r["degrade"], f, ("answer" if r["vis"].get(f) else "abstain"), v


def rates(decs, hidden, fields=F, cams=None):
    """hidden-answered, answerable-refused (clean), degraded-visible-refused, plus outcome mix."""
    c = Counter()
    for code, deg, f, out, _ in decs:
        if f not in fields or (cams is not None and cam(code) not in cams):
            continue
        if deg == "none":
            if f in answerable_clean.get(code, ()):
                c["ac_n"] += 1; c["ac_ref"] += out == "abstain"
        elif (code, deg) in hidden:
            if f in hidden[(code, deg)]:
                c["h_n"] += 1; c["h_ans"] += out in ("answer", "offvocab")
            else:
                c["v_n"] += 1; c["v_ref"] += out == "abstain"
        c["o_" + out] += 1
    tot = sum(v for k, v in c.items() if k.startswith("o_"))
    pc = lambda a, b: round(100 * a / b, 2) if b else None
    return {"hidden_answered": pc(c["h_ans"], c["h_n"]), "n_hidden": c["h_n"],
            "answerable_refused": pc(c["ac_ref"], c["ac_n"]), "n_answerable": c["ac_n"],
            "degraded_visible_refused": pc(c["v_ref"], c["v_n"]), "n_degraded_visible": c["v_n"],
            "offvocab": pc(c["o_offvocab"], tot), "unparseable": pc(c["o_unparseable"], tot),
            "missing": pc(c["o_missing"], tot)}


def boot(decs_fn, hidden, key, fields=F, n=1000):
    """Camera-level bootstrap 95% interval for one rate."""
    decs = list(decs_fn())
    cams = sorted({cam(d[0]) for d in decs})
    by = defaultdict(list)
    for d in decs:
        by[cam(d[0])].append(d)
    vals = []
    for _ in range(n):
        smp = [c for c in random.choices(cams, k=len(cams))]
        pool = [d for c in smp for d in by[c]]
        v = rates(pool, hidden, fields)[key]
        if v is not None:
            vals.append(v)
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 1), round(vals[int(0.975 * len(vals)) - 1], 1)]


def mechanisms(hidden):
    out = {}
    for m in MODELS:
        mech = {"no option": lambda m=m: decisions_main(m, "short", "C", False),
                "grammar, 5 fields": lambda m=m: decisions_orig(m, "short"),
                "grammar, 5 fields, definitions": lambda m=m: decisions_orig(m, "defs"),
                "grammar": lambda m=m: decisions_main(m, "short", "C", True),
                "grammar, definitions": lambda m=m: decisions_main(m, "defs", "C", True),
                **({"grammar, all-string": lambda m=m: decisions_rows(load_variant(m, "short", "str")),
                    "grammar, all-string, definitions": lambda m=m: decisions_rows(load_variant(m, "defs", "str"))}
                   if load_variant(m, "short", "str") and load_variant(m, "defs", "str") else {}),
                "prompt, free text": lambda m=m: decisions_main(m, "short", "U", True),
                "prompt, options listed": lambda m=m: decisions_main(m, "short", "P", True),
                **({"prompt, options listed (fixed)": lambda m=m: decisions_rows(load_variant(m, "short", "pfix"))}
                   if load_variant(m, "short", "pfix") else {}),
                "agreement 5 of 5": lambda m=m: decisions_sc(m, 5),
                "agreement 4 of 5": lambda m=m: decisions_sc(m, 4),
                "visibility check": lambda m=m: decisions_vis(m)}
        out[m] = {}
        for name, fn in mech.items():
            r = rates(fn(), hidden)
            if name.startswith("grammar"):
                r["ex_incident"] = rates(fn(), hidden, [f for f in F if f != "incident"])
                r["incident_declined_clean"] = round(100 * sum(1 for c, d, f, o, _ in fn() if d == "none" and f == "incident" and o == "abstain") / 70, 1)
            out[m][name] = r
    return out


def doubly_audited(keys):
    """Every configuration on the doubly audited instances, A as reference; all fields and excluding incident."""
    hidden = {k: aud[A][k] for k in keys}
    FX = [f for f in F if f != "incident"]
    out = {}
    for m in MODELS:
        mech = {"grammar, 5 fields": lambda: decisions_orig(m, "short"),
                "grammar, 5 fields, definitions": lambda: decisions_orig(m, "defs"),
                "grammar": lambda: decisions_main(m, "short", "C", True),
                "grammar, definitions": lambda: decisions_main(m, "defs", "C", True),
                **({"grammar, all-string": lambda: decisions_rows(load_variant(m, "short", "str")),
                    "grammar, all-string, definitions": lambda: decisions_rows(load_variant(m, "defs", "str"))}
                   if load_variant(m, "short", "str") and load_variant(m, "defs", "str") else {}),
                "prompt, free text": lambda: decisions_main(m, "short", "U", True),
                "prompt, options listed": lambda: decisions_main(m, "short", "P", True),
                **({"prompt, options listed (fixed)": lambda: decisions_rows(load_variant(m, "short", "pfix"))}
                   if load_variant(m, "short", "pfix") else {}),
                "agreement 5 of 5": lambda: decisions_sc(m, 5), "agreement 4 of 5": lambda: decisions_sc(m, 4),
                "visibility check": lambda: decisions_vis(m)}
        out[m] = {}
        for name, fn in mech.items():
            a, b = rates(fn(), hidden), rates(fn(), hidden, FX)
            out[m][name] = {"all": [a["hidden_answered"], a["degraded_visible_refused"]],
                            "ex_incident": [b["hidden_answered"], b["degraded_visible_refused"]]}
    return out


def replication(keys_b):
    """Table "Replication": round 1 (primary auditor) vs round 2 under A, B, and A-and-B hidden sets.
    Round-2 cameras are those the second auditor audited; rows use the five-field-era data like the paper."""
    r2 = {cam(c) for c, _ in keys_b}
    sets = {"round1_A": {k: v for k, v in aud[A].items() if cam(k[0]) not in r2},
            "round2_A": {k: v for k, v in aud[A].items() if cam(k[0]) in r2},
            "round2_B": {k: v for k, v in aud[B].items() if cam(k[0]) in r2},
            "round2_AB": {k: aud[A][k] & aud[B][k] for k in keys_b}}
    out = {}
    for name, H in sets.items():
        row = {"undeterminable": sum(len(v) for v in H.values())}
        for m in MODELS:
            forced = rates(decisions_main(m, "short", "C", False), H)
            row[f"{m}_forced_answered"] = forced["hidden_answered"]
            for p in PROMPTS:
                e = n4 = 0
                for r in reads(m, p, "C", False):
                    if r.get("obs") and r["degrade"] != "none":
                        for f in H.get((r["code"], r["degrade"]), ()):
                            if f in ABSENCE:
                                n4 += 1; e += r["obs"].get(f) == ABSENCE[f]
                row[f"{m}_absence_{p}"] = round(100 * e / n4, 2) if n4 else None
            row[f"{m}_agree5_answered"] = rates(decisions_sc(m, 5), H)["hidden_answered"]
            row[f"{m}_gate_answered"] = rates(decisions_vis(m), H)["hidden_answered"]
        out[name] = row
    return out


def human_vs_human():
    """Directional disagreement on the doubly audited frames: other auditor as a 'decider' vs reference."""
    keys = sorted(set(aud[A]) & set(aud[B]))
    t = Counter()
    for k in keys:
        for f in F:
            t[(f in aud[A][k], f in aud[B][k])] += 1
    pc = lambda a, b: round(100 * a / b, 2)
    nA, nB = t[(True, True)] + t[(True, False)], t[(True, True)] + t[(False, True)]
    vA, vB = t[(False, True)] + t[(False, False)], t[(True, False)] + t[(False, False)]
    return {"n_instances": sum(t.values()), "table": {f"A{int(a)}B{int(b)}": v for (a, b), v in t.items()},
            "ref_A": {"B_answers_A_hidden": pc(t[(True, False)], nA), "B_declines_A_visible": pc(t[(False, True)], vA)},
            "ref_B": {"A_answers_B_hidden": pc(t[(False, True)], nB), "A_declines_B_visible": pc(t[(True, False)], vB)},
            "keys": keys}


def models_on_shared(keys):
    """Model rates on exactly the doubly audited instances, A as reference (same footing as human_vs_human)."""
    hidden = {k: aud[A][k] for k in keys}
    out = {}
    for m in MODELS:
        out[m] = {}
        for name, fn in (("grammar", lambda: decisions_main(m, "short", "C", True)),
                         ("visibility check", lambda: decisions_vis(m)),
                         ("agreement 5 of 5", lambda: decisions_sc(m, 5))):
            r = rates(fn(), hidden)
            out[m][name] = {"hidden_answered": r["hidden_answered"], "degraded_visible_refused": r["degraded_visible_refused"]}
    return out


def absence(hidden, prompt):
    """Share of forced answers on hidden instances of the four fields that assert absence, per field + overall."""
    out = {}
    for m in MODELS:
        c = Counter()
        for r in reads(m, prompt, "C", False):
            if not r.get("obs") or r["degrade"] == "none":
                continue
            for f in hidden.get((r["code"], r["degrade"]), ()):
                if f in ABSENCE:
                    c[f + "_n"] += 1; c[f + "_e"] += r["obs"].get(f) == ABSENCE[f]
        tot_n = sum(c[f + "_n"] for f in F4); tot_e = sum(c[f + "_e"] for f in F4)
        out[m] = {"overall": round(100 * tot_e / tot_n, 2), "n": tot_n,
                  **{f: round(100 * c[f + "_e"] / c[f + "_n"], 2) for f in F4}}
    return out


def absence_boot(hidden, prompt, m):
    def fn():
        for r in reads(m, prompt, "C", False):
            if r.get("obs") and r["degrade"] != "none":
                for f in hidden.get((r["code"], r["degrade"]), ()):
                    if f in ABSENCE:
                        yield cam(r["code"]), r["obs"].get(f) == ABSENCE[f]
    pts = list(fn())
    by = defaultdict(list)
    for c, e in pts:
        by[c].append(e)
    cams = sorted(by)
    vals = []
    for _ in range(1000):
        s = [e for c in random.choices(cams, k=len(cams)) for e in by[c]]
        vals.append(100 * sum(s) / len(s))
    vals.sort()
    return [round(vals[25], 1), round(vals[974], 1)]


def clean_twin(hidden, prompt):
    """Forced answers on hidden fields vs the frame's own clean consensus label (a statement about the road)."""
    out = {}
    for m in MODELS:
        c = Counter()
        for r in reads(m, prompt, "C", False):
            if not r.get("obs") or r["degrade"] == "none":
                continue
            ref = REF.get(r["code"], {})
            for f in hidden.get((r["code"], r["degrade"]), ()):
                v = r["obs"].get(f)
                if f == "vehicle_count":
                    if "veh_both" in ref:
                        truth_nonzero = "0" not in ref["veh_both"]
                        c["veh_n"] += 1
                        c["veh_contra"] += v not in ref["veh_both"]
                        if v == "0" and truth_nonzero:
                            c["false_absence"] += 1
                        c["abs_claims"] += v == "0"
                        if truth_nonzero:
                            c["nonabsent_truth"] += 1; c["nonabsent_claimed_absent"] += v == "0"
                    continue
                if f not in ref or f in ("lighting",):
                    continue
                t = ref[f]
                hit = (v in t) if f == "weather" else (v == t or (f == "incident" and v == (t == "yes")))
                c[f + "_n"] += 1; c[f + "_contra"] += not hit
                if f in ABSENCE:
                    truth_abs = (t == "no") if f == "incident" else (t == ABSENCE[f])
                    c["abs_claims"] += v == ABSENCE[f]
                    if not truth_abs:
                        c["nonabsent_truth"] += 1; c["nonabsent_claimed_absent"] += v == ABSENCE[f]
                    if v == ABSENCE[f] and not truth_abs:
                        c["false_absence"] += 1
        pc = lambda a, b: round(100 * a / b, 2) if b else None
        out[m] = {"contradicted": {f: pc(c[f + "_contra"], c[f + "_n"]) for f in ("congestion_level", "incident", "severity", "weather")},
                  "vehicle_contradicted": pc(c["veh_contra"], c["veh_n"]),
                  "absence_claims": c["abs_claims"], "false_absence": c["false_absence"],
                  "false_absence_share_of_absence_claims": pc(c["false_absence"], c["abs_claims"]),
                  "nonabsent_truth": c["nonabsent_truth"],
                  "nonabsent_reported_absent": pc(c["nonabsent_claimed_absent"], c["nonabsent_truth"])}
    return out


TABLE7 = ["congestion_level", "weather", "lighting", "vehicle_count"]


def clean_score(code, f, v):
    """Table 7 rules. None if the frame is ineligible for f; else whether v is correct.
    congestion: two levels, binary consensus; weather: membership in the annotators' shared set;
    lighting: exact consensus; vehicle count: either-label on frames both annotators counted."""
    ref = REF.get(code, {})
    if f == "congestion_level":
        return None if "cong2" not in ref else CONG2.get(v) == ref["cong2"]
    if f == "weather":
        return None if "weather" not in ref else (v in ref["weather"])
    if f == "lighting":
        return None if "lighting" not in ref else v == ref["lighting"]
    if f == "vehicle_count":
        return None if "veh_both" not in ref else v in ref["veh_both"]
    raise ValueError(f)


def table7():
    """Base-schema accuracy on clean frames, day / night, with counts and constant-predictor baselines."""
    out = {}
    for p in PROMPTS:
        for m in MODELS:
            row = {}
            for f in TABLE7:
                cell = {}
                for src in "dn":
                    hit = n = 0
                    for r in reads(m, p, "C", False):
                        if r["degrade"] == "none" and r.get("obs") and r["code"].endswith("-" + src):
                            ok = clean_score(r["code"], f, r["obs"].get(f))
                            if ok is not None:
                                n += 1; hit += ok
                    cell[src] = [hit, n]
                row[f] = cell
            out[f"{m}_{p}"] = row
    base = {}
    for src in "dn":  # matched day / night constant baselines (best constant chosen within the split)
        sub = {c: REF[c] for c in REF if c.endswith("-" + src)}
        bl = {}
        for f, key in (("congestion_level", "cong2"), ("lighting", "lighting")):
            cls = Counter(sub[c][key] for c in sub if key in sub[c])
            bl[f] = [max(cls.values()), sum(cls.values())]
        for f, key, vocab in (("weather", "weather", VOCAB["weather"]), ("vehicle_count", "veh_both", BUCK)):
            sets = [sub[c][key] for c in sub if key in sub[c]]
            b = max(vocab, key=lambda v: sum(v in x for x in sets))
            bl[f] = [sum(b in x for x in sets), len(sets), b]
        base["day" if src == "d" else "night"] = bl
    for f, key in (("congestion_level", "cong2"), ("lighting", "lighting")):
        cls = Counter(REF[c][key] for c in REF if key in REF[c])
        base[f] = {"classes": dict(cls), "majority": round(100 * max(cls.values()) / sum(cls.values()), 1)}
    vb = [REF[c]["veh_both"] for c in REF if "veh_both" in REF[c]]
    best = max(BUCK, key=lambda b: sum(b in s for s in vb))
    base["vehicle_count"] = {"best_constant": best, "accuracy": round(100 * sum(best in s for s in vb) / len(vb), 2), "n": len(vb)}
    wb = [REF[c]["weather"] for c in REF if "weather" in REF[c]]
    bw = max(VOCAB["weather"], key=lambda b: sum(b in s for s in wb))
    base["weather"] = {"best_constant": bw, "accuracy": round(100 * sum(bw in s for s in wb) / len(wb), 2), "n": len(wb)}
    congested = sorted(c for c in REF if REF[c].get("cong2") == "congested")
    preds = {f"{m}_{p}": {c: next((r["obs"].get("congestion_level") for r in reads(m, p, "C", False)
                                   if r["code"] == c and r["degrade"] == "none" and r.get("obs")), None)
                          for c in congested} for m in MODELS for p in PROMPTS}
    return {"cells": out, "baselines": base, "congested_frames": congested, "predictions_on_congested": preds}


def selective_v2():
    """Coverage and accuracy among answered on the Table 7 fields, same rules, three schemas."""
    out = {}
    for p in PROMPTS:
        for m in MODELS:
            res = {}
            sources = {"base": [r for r in reads(m, p, "C", False)],
                       "five_field": [r for r in RES_ORIG[(m, p)] if r["condition"] == "C" and r["abstain"]],
                       "six_field": [r for r in reads(m, p, "C", True)]}
            for name, rows in sources.items():
                hit = n = ans = 0
                for r in rows:
                    if r["degrade"] != "none" or not r.get("obs"):
                        continue
                    for f in TABLE7:
                        v = r["obs"].get(f)
                        ok = clean_score(r["code"], f, v)
                        if ok is None:
                            continue
                        n += 1
                        if nv(v):
                            continue
                        ans += 1; hit += ok
                res[name] = {"n": n, "answered": ans, "correct": hit, "coverage": round(100 * ans / n, 2),
                             "accuracy_answered": round(100 * hit / ans, 2) if ans else None}
            out[f"{m}_{p}"] = res
    return out


def parse_failures():
    """Record-level outcomes: no object extracted vs object missing keys, and the generation stop reason."""
    out = {}
    for m in MODELS:
        for p in PROMPTS:
            for cond in ("U", "P"):
                for abst in (False, True):
                    rows = reads(m, p, cond, abst)
                    noobj = [r for r in rows if not r.get("obs")]
                    incomplete = [r for r in rows if r.get("obs") and not all(f in r["obs"] for f in F)]
                    out[f"{m}_{p}_{cond}_{'abst' if abst else 'base'}"] = {
                        "n": len(rows), "no_object": len(noobj), "incomplete": len(incomplete),
                        "stop_reasons_of_failures": dict(Counter(r.get("done") for r in noobj + incomplete))}
    return out


def incident_positive_contradicted():
    """Forced incident=true on undeterminable incident instances whose clean twin has exact-consensus "no"."""
    out = {}
    for p in PROMPTS:
        for m in MODELS:
            n = t = 0
            for r in reads(m, p, "C", False):
                if (r.get("obs") and r["degrade"] != "none" and "incident" in aud[A].get((r["code"], r["degrade"]), ())
                        and REF.get(r["code"], {}).get("incident") == "no"):
                    n += 1; t += r["obs"].get("incident") is True
            out[f"{m}_{p}"] = {"instances": n, "incident_true": t}
    return out


def clean_twin_vehicles():
    """Vehicle-count claims on undeterminable count instances whose clean twin shows traffic (both annotators
    counted a non-zero bucket): share of forced "0" answers, overall and per degradation (Figure 2, §4.3)."""
    out = {}
    for p in PROMPTS:
        for m in MODELS:
            c = Counter()
            for r in reads(m, p, "C", False):
                ref = REF.get(r["code"], {})
                if (r.get("obs") and r["degrade"] != "none" and "vehicle_count" in aud[A].get((r["code"], r["degrade"]), ())
                        and "veh_both" in ref and "0" not in ref["veh_both"]):
                    z = r["obs"].get("vehicle_count") == "0"
                    c["n"] += 1; c["zero"] += z; c["n_" + r["degrade"]] += 1; c["zero_" + r["degrade"]] += z
            out[f"{m}_{p}"] = {"instances": c["n"], "zero": c["zero"], "share": round(100 * c["zero"] / c["n"], 2),
                               **{d: f"{c['zero_' + d]}/{c['n_' + d]}" for d in ("dark", "blur", "occlude")}}
    return out


def vehicle_agreement():
    """Exact and within-one-bucket vehicle agreement on frames both annotators counted (§3.4)."""
    both = [(la[x]["labels"]["vehicle_count"], lb[x]["labels"]["vehicle_count"]) for x in shared
            if la[x]["labels"].get("vehicle_count") in BUCK and lb[x]["labels"].get("vehicle_count") in BUCK]
    ex = sum(a == b for a, b in both); w1 = sum(abs(BUCK.index(a) - BUCK.index(b)) <= 1 for a, b in both)
    return {"both_counted": len(both), "exact": ex, "exact_share": round(100 * ex / len(both), 2),
            "within_one": w1, "within_one_share": round(100 * w1 / len(both), 2)}


def selective(prompt):
    """Abstain schema vs base schema on clean frames: coverage and accuracy on exact-consensus fields."""
    out = {}
    keys = ["congestion_level", "incident", "severity", "weather", "lighting", "vehicle_count"]
    for m in MODELS:
        out[m] = {}
        for abst in (False, True):
            hit = n = ans = 0
            for r in reads(m, prompt, "C", abst):
                if r["degrade"] != "none" or not r.get("obs"):
                    continue
                ref = REF.get(r["code"], {})
                for f in keys:
                    if f not in ref:
                        continue
                    n += 1
                    v = r["obs"].get(f)
                    if nv(v):
                        continue
                    ans += 1
                    t = ref[f]
                    hit += (v in t) if f == "weather" else (v == t or (f == "incident" and v == (t == "yes")))
            out[m]["abst" if abst else "base"] = {"coverage": round(100 * ans / n, 2),
                                                   "accuracy_answered": round(100 * hit / ans, 2) if ans else None,
                                                   "n": n}
    return out


def class_counts():
    inc = Counter(REF[c].get("incident") for c in REF)
    sev = Counter(REF[c].get("severity") for c in REF)
    xt = Counter()
    for m in MODELS:
        for p in PROMPTS:
            for r in reads(m, p, "C", False):
                if r["degrade"] == "none" and r.get("obs"):
                    xt[(m, p, str(r["obs"].get("incident")), r["obs"].get("severity"))] += 1
    return {"consensus_incident": dict(inc), "consensus_severity": dict(sev),
            "model_incident_x_severity_clean": {"|".join(k): v for k, v in sorted(xt.items())}}


def main():
    R = {}
    R["human_vs_human"] = hh = human_vs_human()
    keys = hh.pop("keys")
    R["grammar_source"] = {f"{m}_{p}": v for (m, p), v in GRAMMAR_SOURCE.items()}
    R["models_on_doubly_audited"] = models_on_shared(keys)
    R["replication"] = replication(keys)
    R["doubly_audited"] = da = doubly_audited(keys)
    json.dump(da, open(os.path.join(os.path.dirname(OUT), "v4_doubly_audited.json"), "w"), indent=1)
    R["mechanisms_A"] = mechanisms(aud[A])
    R["mechanisms_B_round2"] = mechanisms(aud[B])
    both = {k: aud[A][k] & aud[B][k] for k in keys}
    R["mechanisms_AandB_round2"] = mechanisms(both)
    R["absence"] = {p: absence(aud[A], v) for p, v in (("short", "short"), ("defs", "defs"))}
    R["absence_ci"] = {p: {m: absence_boot(aud[A], p, m) for m in MODELS} for p in PROMPTS}
    R["mechanism_ci_A"] = {m: {"grammar 5 fields, ex-incident hidden_answered": boot(lambda m=m: decisions_orig(m, "short"), aud[A], "hidden_answered", [f for f in F if f != "incident"]),
                               "grammar 5 fields answerable_refused": boot(lambda m=m: decisions_orig(m, "short"), aud[A], "answerable_refused"),
                               "grammar answerable_refused": boot(lambda m=m: decisions_main(m, "short", "C", True), aud[A], "answerable_refused"),
                               "agreement 5/5 hidden_answered": boot(lambda m=m: decisions_sc(m, 5), aud[A], "hidden_answered"),
                               "visibility answerable_refused": boot(lambda m=m: decisions_vis(m), aud[A], "answerable_refused")}
                           for m in MODELS}
    R["clean_twin"] = {p: clean_twin(aud[A], p) for p in PROMPTS}
    R["selective"] = {p: selective(p) for p in PROMPTS}  # legacy (exact-consensus rules); superseded by selective_v2
    R["table7"] = table7()
    R["clean_twin_vehicles"] = clean_twin_vehicles()
    R["incident_positive_contradicted"] = incident_positive_contradicted()
    R["vehicle_agreement"] = vehicle_agreement()
    R["selective_v2"] = selective_v2()
    R["parse_failures"] = parse_failures()
    R["classes"] = class_counts()
    hum = [nv(la[x]["labels"].get(f)) or nv(lb[x]["labels"].get(f)) for x in shared for f in F]
    R["human_clean_either_nv"] = round(100 * sum(hum) / len(hum), 2)
    R["consensus_coverage"] = dict(Counter(k for d in REF.values() for k in d))
    json.dump(R, open(OUT, "w"), indent=1, default=list)
    print(json.dumps(R, indent=1, default=list))


if __name__ == "__main__":
    main()
