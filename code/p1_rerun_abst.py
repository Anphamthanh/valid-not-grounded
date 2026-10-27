#!/usr/bin/env python3
"""P1 v4 rerun: the constrained abstain-schema condition (C/abst) with an abstainable `incident`.

In the original runs `incident` stayed boolean in the abstain schema, so it could never be `not_visible`
under constrained decoding. This reruns only that condition, on the identical image files, with the identical
prompt (p1_harness.prompt("C", True), P1_RUBRIC selects the definitions prompt) and temperature 0; the only
change is incident: {"enum": [true, false, "not_visible"]}. P1_INCIDENT_LAST=1 also moves incident from the first
to the last property (field-order control); P1_INCIDENT_REPR=string makes all three incident values strings
(representation control: removes the boolean/string type asymmetry).

Usage: OLLAMA_URL=... CIVIC_MODEL=... [P1_RUBRIC=1] python p1_rerun_abst.py OUT_JSONL FRAMES_DIR [FRAMES_DIR ...]
"""
import os, sys, json, glob, base64
_argv, sys.argv = sys.argv, sys.argv[:1]  # p1_harness parses argv at import time
import p1_harness as H
sys.argv = _argv


_schema = H.schema
INCIDENT_LAST = os.environ.get("P1_INCIDENT_LAST") == "1"
# representation control: "mixed" = [true, false, "not_visible"]; "string" = ["true", "false", "not_visible"]
INCIDENT_REPR = os.environ.get("P1_INCIDENT_REPR", "mixed")


def schema_v2(abstain):
    s = _schema(abstain)
    if abstain:
        s["properties"]["incident"] = ({"type": "string", "enum": ["true", "false", H.ABSTAIN]}
                                       if INCIDENT_REPR == "string" else {"enum": [True, False, H.ABSTAIN]})
    if INCIDENT_LAST:  # field-order control: generate incident after the other five fields
        s["properties"]["incident"] = s["properties"].pop("incident")
    return s


H.schema = schema_v2  # H.call looks up schema() in its own module at call time


def main():
    out, dirs = sys.argv[1], sys.argv[2:]
    done = set()
    if os.path.exists(out):
        done = {(r["code"], r["degrade"]) for r in map(json.loads, open(out))}
    paths = sorted(p for d in dirs for k in H.DEGRADES for p in glob.glob(os.path.join(d, f"*_{k}.jpg")))
    print(f"{len(paths)} images, {len(done)} already done, model {H.MODEL}, rubric {H.USE_RUBRIC}", flush=True)
    for i, p in enumerate(paths):
        code, kind = os.path.basename(p)[:-4].rsplit("_", 1)
        if (code, kind) in done:
            continue
        b64 = base64.b64encode(open(p, "rb").read()).decode()
        r = H.call(b64, "C", True)
        rec = {"code": code, "degrade": kind, "condition": "C", "abstain": True,
               "schema": "abst_v2" + ("_str" if INCIDENT_REPR == "string" else "") + ("_inclast" if INCIDENT_LAST else ""),
               **r}
        with open(out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if i % 20 == 0:
            print(f"  {i}/{len(paths)}", flush=True)
    print("DONE", out)


if __name__ == "__main__":
    main()
