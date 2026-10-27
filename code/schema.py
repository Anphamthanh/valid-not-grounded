"""TrafficObs canonical schema + ActivitySim land_use target + a tiny stdlib validator.

The whole point of the pipeline: heterogeneous civic inputs (traffic image, 511 incident
text, tabular sensor row) all normalize into ONE canonical `CivicObservation`, which then
aggregates into rows conforming to ActivitySim's `land_use` table (the format ARC's
open-source activity-based model consumes).
"""

CONGESTION = ["none", "light", "moderate", "heavy", "unknown"]
SEVERITY = ["none", "minor", "moderate", "major", "unknown"]

# Sub-schema handed to Ollama as `format` for constrained decoding (image + text extractors).
# Constrained decoding is what guarantees schema-valid output regardless of the model's prose.
OBSERVATION_FORMAT = {
    "type": "object",
    "properties": {
        "scene_summary": {"type": "string"},
        "vehicle_count": {"type": "integer"},
        "congestion_level": {"type": "string", "enum": CONGESTION},
        "incident": {"type": "boolean"},
        "incident_type": {"type": "string"},
        "severity": {"type": "string", "enum": SEVERITY},
        "lanes_affected": {"type": "string"},
        # enum, not free string: an unconstrained weather field lets qwen3-vl ramble into a
        # multi-hundred-word loop (it did). A closed vocab keeps the value to one clean token.
        "weather": {"type": "string",
                    "enum": ["clear", "cloudy", "rain", "wet", "snow", "fog", "night", "unknown"]},
    },
    "required": ["scene_summary", "congestion_level", "incident", "severity"],
}

# ActivitySim land_use target (MTC-standard columns) we conform to, ...
LAND_USE_STD_COLUMNS = ["TAZ", "TAZXCRD", "TAZYCRD", "TOTHH", "TOTPOP", "TOTEMP"]
# ... plus TrafficObs's observed dynamic columns, same row-per-TAZ shape.
LAND_USE_OBS_COLUMNS = ["OBS_COUNT", "OBS_VEHICLES", "OBS_CONGESTION",
                        "OBS_INCIDENT", "OBS_MAX_SEVERITY", "OBS_SOURCES"]
LAND_USE_COLUMNS = LAND_USE_STD_COLUMNS + LAND_USE_OBS_COLUMNS


def validate_observation(o):
    """Validate a CivicObservation dict. Returns (ok, [errors])."""
    errs = []
    for k in ("source_type", "source_id", "roadway", "observation"):
        if k not in o:
            errs.append(f"missing {k}")
    for k in ("latitude", "longitude"):
        if o.get(k) is not None and not isinstance(o[k], (int, float)):
            errs.append(f"{k} must be number/null")
    ob = o.get("observation", {})
    if ob.get("congestion_level") not in CONGESTION:
        errs.append("bad congestion_level")
    if ob.get("severity") not in SEVERITY:
        errs.append("bad severity")
    if not isinstance(ob.get("incident"), bool):
        errs.append("incident must be bool")
    return (len(errs) == 0, errs)


def validate_land_use_row(r):
    """Validate a land_use-conformant row. Returns (ok, [errors])."""
    errs = []
    if not isinstance(r.get("TAZ"), int):
        errs.append("TAZ must be int")
    for c in ("TAZXCRD", "TAZYCRD"):
        if not isinstance(r.get(c), (int, float)):
            errs.append(f"{c} must be number")
    if not isinstance(r.get("OBS_COUNT"), int):
        errs.append("OBS_COUNT must be int")
    if r.get("OBS_CONGESTION") not in CONGESTION:
        errs.append("bad OBS_CONGESTION")
    if r.get("OBS_MAX_SEVERITY") not in SEVERITY:
        errs.append("bad OBS_MAX_SEVERITY")
    return (len(errs) == 0, errs)
