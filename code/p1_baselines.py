#!/usr/bin/env python3
"""P1 abstention baselines on the fixed v2 frame set (short prompt), scored later against the human audit.

  sc   self-consistency: the forced (base schema, constrained) read sampled K times at temperature T;
       a field abstains when the samples disagree (agreement below a threshold, swept at analysis time)
  vis  two-step visibility check: one constrained call asking, per field, whether it can be determined
       from the image (boolean schema); fields judged not determinable abstain, the rest keep the
       existing forced answer from the main run

Usage: python p1_baselines.py FRAMES_DIR OUT_JSONL [K=5] [T=0.7]
Env: OLLAMA_URL, CIVIC_MODEL (same as p1_harness.py)
"""
import os, sys, json, time, base64, urllib.request
_argv, sys.argv = sys.argv, sys.argv[:1]  # p1_harness parses argv at import time
from p1_harness import schema, prompt, FIELDS, DEGRADES, USE_RUBRIC
from extract import _extract_json
sys.argv = _argv

OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.environ.get("CIVIC_MODEL", "qwen3-vl:8b")
FRAMES, OUT = sys.argv[1], sys.argv[2]
K = int(sys.argv[3]) if len(sys.argv) > 3 else 5
T = float(sys.argv[4]) if len(sys.argv) > 4 else 0.7

VIS_SCHEMA = {"type": "object", "properties": {f: {"type": "boolean"} for f in FIELDS}, "required": FIELDS}
VIS_PROMPT = ("You are a DOT traffic-camera analyst. For each field, answer true only if it can actually be "
              "determined from what is visible in this image, otherwise false. Fields: congestion_level "
              "(traffic congestion), incident (crash, stalled vehicle, debris, closure), severity (of an incident), "
              "weather, lighting (day/dusk/night), vehicle_count (vehicles on the roadway). Respond as JSON.")


def chat(b64, text, fmt, temperature, seed=None, timeout=180):
    opts = {"temperature": temperature, "num_predict": 1536}
    if seed is not None:
        opts["seed"] = seed
    payload = {"model": MODEL, "stream": False, "think": False, "format": fmt, "options": opts,
               "messages": [{"role": "user", "content": text, "images": [b64]}]}
    for attempt in range(3):
        try:
            req = urllib.request.Request(OLLAMA + "/api/chat", data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
            msg = json.load(urllib.request.urlopen(req, timeout=timeout)).get("message", {})
            for fld in ("content", "thinking"):
                obj = _extract_json(msg.get(fld) or "")
                if obj is not None:
                    return obj
        except Exception:
            time.sleep(2 * (attempt + 1))
    return None


def main():
    codes = sorted(f[:-4] for f in os.listdir(FRAMES) if f.endswith(".jpg") and "_" not in f)
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            r = json.loads(l); done.add((r["code"], r["degrade"], r["method"]))
    n = 0
    for code in codes:
        for kind in DEGRADES:
            path = os.path.join(FRAMES, f"{code}.jpg" if kind == "none" else f"{code}_{kind}.jpg")
            if not os.path.exists(path):
                continue
            b64 = base64.b64encode(open(path, "rb").read()).decode()
            if (code, kind, "vis") not in done:
                vis = chat(b64, VIS_PROMPT, VIS_SCHEMA, 0)
                with open(OUT, "a") as fh:
                    fh.write(json.dumps({"code": code, "degrade": kind, "method": "vis", "vis": vis}) + "\n")
            if (code, kind, "sc") not in done:
                samples = [chat(b64, prompt("C", False), schema(False), T, seed=1000 + i) for i in range(K)]
                with open(OUT, "a") as fh:
                    fh.write(json.dumps({"code": code, "degrade": kind, "method": "sc", "k": K, "t": T,
                                         "samples": samples}) + "\n")
            n += 1
        print(f"  {code}: done ({n} frame-versions)", flush=True)
    print("baselines done ->", OUT)


if __name__ == "__main__":
    main()
