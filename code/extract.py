"""Extractors: turn each heterogeneous input into the SAME canonical CivicObservation.

  image   -> Qwen3-VL (schema-constrained)      [ML / vision]
  text    -> Qwen3-VL as an LLM (schema-constrained) on real 511 incident text  [ML / NLP]
  tabular -> deterministic mapping of a count-station row  [rules]

VLM/LLM inference hits an Ollama endpoint (OLLAMA_URL). Constrained decoding via the
`format` field is what guarantees schema-valid JSON — the model only supplies the values.
"""
import json, base64, os, urllib.request
from schema import OBSERVATION_FORMAT, CONGESTION, SEVERITY

OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.environ.get("CIVIC_MODEL", "qwen3-vl:8b")


def _extract_json(s):
    """First *balanced-brace* JSON object in s; repair a truncated tail.

    qwen3-vl (even with think=False) can emit the JSON then keep talking, so a naive
    first-{ .. last-} grab picks up trailing prose braces and fails. We scan for the first
    complete object instead, and if generation was cut mid-object we try to close it.
    """
    if not s:
        return None
    i = s.find("{")
    if i == -1:
        return None
    depth, in_str, esc = 0, False, False
    for k in range(i, len(s)):
        c = s[k]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(s[i:k + 1])
                except json.JSONDecodeError:
                    break  # malformed complete object -> fall through to repair
    frag = s[i:].rstrip().rstrip(",")  # truncated: no closing brace was generated
    for tail in ("}", '"}', '"}}', "}}"):
        try:
            return json.loads(frag + tail)
        except json.JSONDecodeError:
            continue
    return None


def _chat(messages, fmt, timeout=180):
    # think=False keeps qwen3-vl fast and short (~0.5s, ~50 tokens); with thinking ON it
    # rambles past num_predict and never emits the JSON (done=length). The JSON lands in
    # `content` or `thinking` (handled below); retry a few times for the occasional truncation.
    # num_predict=1536: the image path needs headroom (qwen3-vl emits the JSON inside its
    # `thinking` stream; 512 truncated it mid-object). Text stops early, so no added cost.
    payload = {"model": MODEL, "stream": False, "think": False, "format": fmt,
               "messages": messages, "options": {"temperature": 0, "num_predict": 1536}}
    data = json.dumps(payload).encode()
    last = ""
    for _ in range(3):
        req = urllib.request.Request(OLLAMA + "/api/chat", data=data,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            resp = json.load(r)
        msg = resp.get("message", {})
        # JSON may land in content or thinking; take the first balanced {...} from whichever parses.
        for field in ("content", "thinking"):
            obj = _extract_json(msg.get(field) or "")
            if obj is not None:
                return obj, resp
        last = json.dumps({k: (msg.get(k) or "")[:200] for k in ("content", "thinking")})
    raise ValueError("no parseable JSON after retry: " + last)


def _perf(resp):
    ec, ed = resp.get("eval_count", 0), resp.get("eval_duration", 1) or 1
    return {"model": resp.get("model"), "eval_count": ec, "tok_s": round(ec / (ed / 1e9), 1)}


def _wrap(stype, sid, roadway, direction, lat, lon, obs, resp=None):
    rec = {"source_type": stype, "source_id": str(sid), "roadway": roadway or "UNKNOWN",
           "direction": direction,
           "latitude": float(lat) if lat is not None else None,
           "longitude": float(lon) if lon is not None else None,
           "observation": obs}
    if resp is not None:
        rec["_perf"] = _perf(resp)
    return rec


def observe_image(image_path, roadway, direction, lat, lon, source_id):
    b64 = base64.b64encode(open(image_path, "rb").read()).decode()
    prompt = ("You are a DOT traffic-camera analyst. Analyze this roadway camera image and return a "
              "structured observation: count visible vehicles, judge congestion_level, note weather, "
              "and set incident=true only if a crash/obstruction is visible. Keep scene_summary to one line.")
    obs, resp = _chat([{"role": "user", "content": prompt, "images": [b64]}], OBSERVATION_FORMAT)
    return _wrap("image", source_id, roadway, direction, lat, lon, obs, resp)


def observe_text(event, source_id=None):
    ctx = (f"Roadway={event.get('RoadwayName')}, Direction={event.get('DirectionOfTravel')}, "
           f"Type={event.get('EventType')}, Severity={event.get('Severity')}, "
           f"Lanes={event.get('LanesAffected')}. Text: {event.get('Description')}")
    prompt = ("Extract a structured traffic observation from this Georgia 511 incident record. "
              "incident=true; map severity from the record; capture incident_type and lanes_affected; "
              "set congestion_level to reflect the disruption; one-line scene_summary.\n\n" + ctx)
    obs, resp = _chat([{"role": "user", "content": prompt}], OBSERVATION_FORMAT)
    return _wrap("text", source_id or event.get("ID"), event.get("RoadwayName"),
                 event.get("DirectionOfTravel"), event.get("Latitude"), event.get("Longitude"), obs, resp)


def observe_tabular(row):
    """Deterministic: a continuous-count / loop-detector CSV row -> CivicObservation."""
    vc = int(float(row["vehicle_count"]))
    occ = float(row.get("occupancy_pct", 0) or 0)
    lvl = "heavy" if occ >= 60 else "moderate" if occ >= 35 else "light" if occ >= 15 else "none"
    obs = {"scene_summary": f"Count station {row['station_id']} on {row['roadway']}: "
                            f"{vc} veh/interval, {occ:.0f}% occupancy",
           "vehicle_count": vc, "congestion_level": lvl, "incident": False, "severity": "none"}
    return _wrap("tabular", row["station_id"], row["roadway"], row.get("direction"),
                 row.get("latitude"), row.get("longitude"), obs)
