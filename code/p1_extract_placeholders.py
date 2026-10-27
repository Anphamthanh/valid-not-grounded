import json, os, hashlib, datetime as dt
L = os.path.expanduser("~/trafficobs/bench/log"); PH = "80d730e70fd38482428f96547b1986e1"
out = open("/tmp/placeholder_obs.jsonl", "w"); n = 0; ts = []; cams = set(); first_ph = None
for l in open(os.path.join(L, "camera_obs.jsonl")):
    o = json.loads(l); n += 1; ts.append(o["ts"]); cams.add(o["code"])
    try:
        if hashlib.md5(open(os.path.join(L, o["frame"]), "rb").read()).hexdigest() == PH:
            out.write(json.dumps({k: o[k] for k in ("ts", "code", "frame", "observation")}) + "\n")
            first_ph = first_ph or o["frame"]
    except Exception:
        pass
meta = {"logged_frames": n, "cameras_ever": len(cams), "first": dt.datetime.fromtimestamp(min(ts)).isoformat(),
        "last": dt.datetime.fromtimestamp(max(ts)).isoformat(), "placeholder_md5": PH, "example_placeholder": first_ph}
json.dump(meta, open("/tmp/placeholder_meta.json", "w"), indent=1); print(meta)
