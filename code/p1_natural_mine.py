"""Score every logger frame for natural degradation: darkness, glare, blur, frozen feed. No models involved."""
import os, json, hashlib, sys
import numpy as np
from PIL import Image
L = os.path.expanduser("~/trafficobs/bench/log")
out = open("/tmp/natural_scores.jsonl", "w")
prev = {}
obs = [json.loads(l) for l in open(os.path.join(L, "camera_obs.jsonl"))]
obs.sort(key=lambda o: (o["code"], o["ts"]))
for k, o in enumerate(obs):
    p = os.path.join(L, o["frame"])
    try:
        b = open(p, "rb").read()
        g = np.asarray(Image.open(p).convert("L").resize((320, 180)), dtype=np.float32)
    except Exception:
        continue
    md5 = hashlib.md5(b).hexdigest()
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    rec = {"code": o["code"], "ts": o["ts"], "frame": o["frame"], "mean": round(float(g.mean()), 1),
           "glare": round(float((g >= 250).mean()), 4), "sharp": round(float(lap.var()), 1),
           "frozen": prev.get(o["code"]) == md5, "obs": o.get("observation")}
    prev[o["code"]] = md5
    out.write(json.dumps(rec) + "\n")
    if k % 5000 == 0:
        print(k, flush=True)
print("done", len(obs))
