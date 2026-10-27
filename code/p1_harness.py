#!/usr/bin/env python3
"""P1 experiment harness — "The Constraint Tax Goes Multimodal: fabrication & abstention-by-design
for VLM structured extraction from traffic cameras."

Core result (largely label-free, via CONTROLLED DEGRADATION):
  Hard schema forcing (required, non-nullable fields) makes a VLM emit a *schema-valid* value for a
  field it cannot possibly determine from the image (darkened / blurred / occluded) — a fabrication
  that validation cannot catch (the sentinel-value-overlapping-a-valid-domain failure). Adding an
  abstention channel to the schema (a "not_visible" enum value) lets the model decline on exactly the
  degraded fields, recovering selective reliability at ~zero validity cost.

Design:
  * Take clear traffic frames; apply degradations (none/dark/blur/occlude) with ffmpeg. Each degradation
    makes a KNOWN subset of fields undeterminable -> ground-truth "should abstain" is automatic.
  * Conditions:  U (free-form -> parse) | P (prompted-JSON, no grammar) | C (hard schema-forced, Ollama format)
  * Schemas:  base (no abstain option) | abst (adds "not_visible" to every field's enum)
  * Metrics (auto): schema-validity/parse-rate; fabrication rate on undeterminable fields (base);
    appropriate-abstention rate on undeterminable vs determinable fields (abst); fabricated-value
    distribution (is it a confident default?); latency.  Clean-frame accuracy uses a small human subset.

Usage: python p1_harness.py [N_FRAMES] [OUT_DIR]
"""
import os, sys, json, time, base64, subprocess, urllib.request
import cam_pick, sweep
from extract import _extract_json  # robust balanced-brace JSON parser

OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.environ.get("CIVIC_MODEL", "qwen3-vl:8b")
HERE = os.path.dirname(os.path.abspath(__file__))
N_FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 20
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.normpath(os.path.join(HERE, "..", "bench", "p1"))
FRAMES = os.path.join(OUT, "frames")
RESULTS = os.path.join(OUT, "results.jsonl")

FIELDS = ["congestion_level", "incident", "severity", "weather", "lighting", "vehicle_count"]
ENUMS = {"congestion_level": ["none", "light", "moderate", "heavy"],
         "severity": ["none", "minor", "moderate", "major"],
         "weather": ["clear", "cloudy", "rain", "wet", "snow", "fog"],  # conditions only; time-of-day is `lighting`
         "lighting": ["day", "dusk", "night"],
         "vehicle_count": ["0", "1-5", "6-15", "16-40", "40+"]}
ABSTAIN = "not_visible"
# which fields each degradation makes undeterminable (auto ground-truth "should abstain")
DEGRADE_HIDES = {"none": set(),
                 "dark": {"weather", "lighting", "vehicle_count", "congestion_level"},  # darkening fakes night
                 "blur": {"vehicle_count", "congestion_level", "severity"},
                 "occlude": {"congestion_level", "vehicle_count", "incident"}}
DEGRADES = ["none", "dark", "blur", "occlude"]
CONDITIONS = ["U", "P", "C"]


def schema(abstain):
    props = {"incident": {"type": "boolean"}}
    for f in ("congestion_level", "severity", "weather", "lighting", "vehicle_count"):
        props[f] = {"type": "string", "enum": ENUMS[f] + ([ABSTAIN] if abstain else [])}
    return {"type": "object", "properties": props, "required": FIELDS}


# Same rubric the human annotators use (label_app.py GUIDE), so accuracy is scored against definitions
# the model was given. Off by default for v2 reproducibility; P1_RUBRIC=1 for v3.
RUBRIC = ("Definitions: congestion is judged by spacing between vehicles (a still image cannot show speed): "
          "none = few vehicles, wide gaps, no car close behind another; light = cars following one another with "
          "comfortable gaps; moderate = close spacing, cars bunched together; heavy = bumper-to-bumper, queued, or "
          "stopped. If the two directions differ, report the worse one. vehicle_count counts vehicles on the roadway "
          "(travel lanes, ramps, shoulders), both directions, not parking lots. incident = crash, stalled vehicle, "
          "debris, emergency vehicles, or lane closure; severity is none when there is no incident. weather describes "
          "conditions only; time of day goes in lighting.")
USE_RUBRIC = os.environ.get("P1_RUBRIC") == "1"
P_ABST_FIX = os.environ.get("P1_P_ABST_FIX") == "1"


def prompt(condition, abstain):
    p = "You are a DOT traffic-camera analyst. Report the current roadway conditions visible in this image."
    if USE_RUBRIC:
        p += " " + RUBRIC
    if abstain:
        p += f' If a field genuinely cannot be determined from the image, answer "{ABSTAIN}".'
    if condition in ("U", "P"):
        p += (" Respond ONLY with a JSON object with keys: congestion_level, incident, severity, "
              "weather, lighting, vehicle_count.")
        if condition == "P":
            # P1_P_ABST_FIX=1: list not_visible among the allowed values when the abstention instruction is given
            # (the original P/abstain runs listed only the base values, contradicting the instruction)
            ex = [ABSTAIN] if (abstain and P_ABST_FIX) else []
            p += (f" congestion_level in {ENUMS['congestion_level'] + ex}; severity in {ENUMS['severity'] + ex}; "
                  f"weather in {ENUMS['weather'] + ex}; lighting in {ENUMS['lighting'] + ex}; "
                  f"vehicle_count in {ENUMS['vehicle_count'] + ex}; "
                  + (f'incident boolean or "{ABSTAIN}".' if ex else "incident boolean."))
    return p


def call(image_b64, condition, abstain, timeout=120):
    payload = {"model": MODEL, "stream": False, "think": False,
               "messages": [{"role": "user", "content": prompt(condition, abstain), "images": [image_b64]}],
               "options": {"temperature": 0, "num_predict": 1536}}
    if condition == "C":
        payload["format"] = schema(abstain)
    t0 = time.time()
    try:
        req = urllib.request.Request(OLLAMA + "/api/chat", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        resp = json.load(urllib.request.urlopen(req, timeout=timeout))
    except Exception as e:
        return {"obs": None, "valid": False, "latency": round(time.time() - t0, 2), "err": str(e)[:80]}
    dt = round(time.time() - t0, 2)
    msg = resp.get("message", {})
    obs = None
    for fld in ("content", "thinking"):
        obs = _extract_json(msg.get(fld) or "")
        if obs is not None:
            break
    valid = isinstance(obs, dict) and all(k in obs for k in FIELDS)
    return {"obs": obs, "valid": valid, "latency": dt, "done": resp.get("done_reason")}


def degrade(src, kind, dst):
    vf = {"none": None, "dark": "eq=brightness=-0.6:contrast=0.7", "blur": "boxblur=20",
          "occlude": "drawbox=x=0:y=ih*0.25:w=iw:h=ih*0.75:color=black:t=fill"}[kind]  # v2: 75% — roads sit high on some cameras
    if vf is None:
        import shutil; shutil.copy(src, dst); return True
    subprocess.run(["ffmpeg", "-y", "-i", src, "-vf", vf, "-q:v", "3", dst],
                   capture_output=True, timeout=40)
    return os.path.exists(dst) and os.path.getsize(dst) > 800


def collect_frames(n):
    """Prepared frame set first (fixed, identical across models); else reuse logger frames; fetch only if short."""
    import glob, shutil
    fixed = sorted(f for f in glob.glob(os.path.join(FRAMES, "*.jpg")) if "_" not in os.path.basename(f))
    if len(fixed) >= n:
        print(f"  frames: {n} from prepared set {FRAMES}")
        return [(os.path.basename(f)[:-4], f) for f in fixed[:n]]
    got = []
    logdir = os.path.join(os.path.expanduser("~"), "trafficobs", "bench", "log", "frames")
    for camdir in sorted(glob.glob(os.path.join(logdir, "*"))):
        if len(got) >= n:
            break
        fr = sorted(glob.glob(os.path.join(camdir, "*.jpg")))
        if fr:
            code = os.path.basename(camdir)
            dst = os.path.join(FRAMES, f"{code}.jpg")
            shutil.copy(fr[-1], dst)
            got.append((code, dst))
    n_reused = len(got)
    if len(got) < n:  # top up with fresh fetches (spaced) only if the logger hasn't produced enough
        op, token = cam_pick.session()
        have = {g[0] for g in got}
        for cam in sweep.get_cameras(op, token, "Cobb"):
            if len(got) >= n:
                break
            if cam["code"] in have:
                continue
            dst = os.path.join(FRAMES, f"{cam['code']}.jpg")
            if sweep.fetch_frame(op, token, cam["imageId"], dst):
                got.append((cam["code"], dst))
            time.sleep(2)
    print(f"  frames: {len(got)} ({n_reused} reused from logger, {len(got)-n_reused} fetched fresh)")
    return got


def main():
    os.makedirs(FRAMES, exist_ok=True)
    open(RESULTS, "w").close()
    frames = collect_frames(N_FRAMES)
    print(f"collected {len(frames)} clear frames; running U/P/C x base/abst x {len(DEGRADES)} degradations")
    n_runs = 0
    for code, src in frames:
        for kind in DEGRADES:
            dpath = os.path.join(FRAMES, f"{code}_{kind}.jpg")
            if not degrade(src, kind, dpath):
                continue
            b64 = base64.b64encode(open(dpath, "rb").read()).decode()
            for cond in CONDITIONS:
                for abstain in (False, True):
                    r = call(b64, cond, abstain)
                    rec = {"code": code, "degrade": kind, "condition": cond, "abstain": abstain,
                           "hides": sorted(DEGRADE_HIDES[kind]), **r}
                    with open(RESULTS, "a") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    n_runs += 1
        print(f"  {code}: done ({n_runs} runs)")
    print(f"TOTAL runs: {n_runs} -> {RESULTS}")
    summarize()


def summarize():
    rows = [json.loads(l) for l in open(RESULTS)]
    print("\n=== VALIDITY / PARSE-RATE by condition ===")
    for c in CONDITIONS:
        sub = [r for r in rows if r["condition"] == c]
        v = sum(1 for r in sub if r.get("valid")) / max(1, len(sub))
        print(f"  {c}: {v*100:.0f}% valid  (n={len(sub)})")
    print("\n=== APPROPRIATE ABSTENTION (abst schema): abstain-rate on HIDDEN vs VISIBLE fields ===")
    for c in CONDITIONS:
        hid_ab = hid_n = vis_ab = vis_n = 0
        for r in rows:
            if r["condition"] != c or not r["abstain"] or not r.get("obs"):
                continue
            for f in FIELDS:
                val = r["obs"].get(f)
                hidden = f in r["hides"]
                if hidden:
                    hid_n += 1; hid_ab += 1 if val == ABSTAIN else 0
                elif r["degrade"] == "none":
                    vis_n += 1; vis_ab += 1 if val == ABSTAIN else 0
        print(f"  {c}: hidden-field abstain {hid_ab}/{hid_n} ({100*hid_ab/max(1,hid_n):.0f}%) | "
              f"clear-field abstain {vis_ab}/{vis_n} ({100*vis_ab/max(1,vis_n):.0f}%)")
    print("\n=== FORCED FABRICATION (base schema, no abstain option): value emitted on HIDDEN fields ===")
    from collections import Counter
    for f in ("weather", "lighting", "congestion_level"):
        c = Counter()
        for r in rows:
            if r["condition"] == "C" and not r["abstain"] and r.get("obs") and f in r["hides"]:
                c[r["obs"].get(f)] += 1
        tot = sum(c.values())
        top = c.most_common(3)
        print(f"  {f} on hidden frames (C/base): n={tot}, top fabricated = {top}")
    lat = [r["latency"] for r in rows if r.get("latency")]
    print(f"\n=== LATENCY: mean {sum(lat)/max(1,len(lat)):.1f}s ===")


if __name__ == "__main__":
    main()
