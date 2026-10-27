#!/usr/bin/env python3
"""TrafficObs human-labeling tool.

Shows a clear traffic frame and one-click buttons for each field; saves human ground-truth labels
to labels.jsonl (append-only). Two annotators can label the same frames (for inter-annotator
agreement) by using distinct ?who= names. Flask on :5003.

Audit mode (/audit): shows the DEGRADED variants (dark/blur/occlude), blind to the degradation type
and shuffled so a camera's variants aren't adjacent. The annotator labels only what is visible;
`not_visible` = undeterminable. This human-verifies the harness's automatic DEGRADE_HIDES ground
truth (-> audit.jsonl).

Verify mode (/verify, needs VERIFY_DIR): one question per image, "is a traffic incident visible?", for the
event-triggered incident captures (incident frames and same-camera controls, shuffled under neutral IDs;
the key stays server-side) -> VERIFY_DIR/../verify.jsonl.

Usage: [AUDIT_KINDS=...] [VERIFY_DIR=...] python label_app.py [FRAMES_DIR] [OUT_DIR]
"""
import os, sys, json, time, glob, random
from flask import Flask, jsonify, send_file, Response, request

HERE = os.path.dirname(os.path.abspath(__file__))
FRAMES = sys.argv[1] if len(sys.argv) > 1 else os.path.normpath(os.path.join(HERE, "..", "bench", "p1", "frames"))
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(FRAMES)
LABELS = os.path.join(OUT, "labels.jsonl")
AUDIT = os.path.join(OUT, "audit.jsonl")
DEGRADES = ("dark", "blur", "occlude")
FIELDS = {"congestion_level": ["none", "light", "moderate", "heavy", "not_visible"],
          "incident": ["no", "yes", "not_visible"],
          "severity": ["none", "minor", "moderate", "major", "not_visible"],
          "weather": ["clear", "cloudy", "rain", "wet", "snow", "fog", "not_visible"],
          "lighting": ["day", "dusk", "night", "not_visible"],
          "vehicle_count": ["0", "1-5", "6-15", "16-40", "40+", "not_visible"]}

app = Flask(__name__)


def _clear_frames():
    # the harness saves clear frames as <code>.jpg and degraded as <code>_<kind>.jpg -> take the clears
    return sorted(f for f in glob.glob(os.path.join(FRAMES, "*.jpg"))
                  if "_" not in os.path.basename(f).rsplit(".", 1)[0].split("-")[-1])


VERIFY_FIELDS = {"incident_visible": ["yes", "no", "cant_tell"]}
# detail questions shown only after "yes"
DETAIL_COND = {"incident_visible": {"yes": {
    "incident_type": ["crash", "stalled_or_disabled_vehicle", "debris", "emergency_response", "lane_closure", "other"],
    "lanes_blocked": ["none_visible", "shoulder_only", "one_lane", "two_lanes", "three_plus", "all_lanes", "cant_tell"],
    "position": ["left", "center", "right", "multiple"]}}}
# incident sets: /verify (VERIFY_DIR; VERIFY_DETAIL=1 adds details) and /incidents (INCIDENTS_DIR; details on).
# Each set: answers -> <dir>/../verify.jsonl; optional per-person lists in <dir>/../assignment.json
SETS = {}
for _mode, _env, _detail in (("verify", "VERIFY_DIR", os.environ.get("VERIFY_DETAIL") == "1"), ("incidents", "INCIDENTS_DIR", True)):
    _d = os.environ.get(_env, "")
    if _d:
        _base = os.path.dirname(_d.rstrip("/"))
        SETS[_mode] = {"dir": _d, "out": os.path.join(_base, "verify.jsonl"),
                       "assign": os.path.join(_base, "assignment.json"), "cond": DETAIL_COND if _detail else {}}


def _required(fields, cond, labels):
    req = dict(fields)
    for k, by_val in cond.items():
        req.update(by_val.get(labels.get(k), {}))
    return [k for k in req if labels.get(k) in (None, "", [])]

# AUDIT_KINDS="glare,lowlight": audit standalone frames of these kinds (natural failures, no clean twin)
STANDALONE_KINDS = [k for k in os.environ.get("AUDIT_KINDS", "").split(",") if k]


def _label_frames():
    # fixed-seed shuffle: day/night interleave, so a partial overlap set (first K) is balanced
    frames = [os.path.basename(f) for f in _clear_frames()]
    random.Random(11).shuffle(frames)
    return frames


def _audit_frames():
    # every degraded variant of the clear frames; fixed-seed shuffle so the order is stable per
    # annotator but a camera's dark/blur/occlude versions don't appear back to back
    if STANDALONE_KINDS:  # natural-failure set: no clean twin, serve every <code>_<kind>.jpg of these kinds
        frames = sorted(os.path.basename(f) for f in glob.glob(os.path.join(FRAMES, "*_*.jpg"))
                        if os.path.basename(f).rsplit(".", 1)[0].rpartition("_")[2] in STANDALONE_KINDS)
        random.Random(7).shuffle(frames)
        return frames
    codes = [os.path.basename(f).rsplit(".", 1)[0] for f in _clear_frames()]
    frames = [f"{c}_{k}.jpg" for c in codes for k in DEGRADES
              if os.path.exists(os.path.join(FRAMES, f"{c}_{k}.jpg"))]
    random.Random(7).shuffle(frames)
    return frames


def _verify_frames(mode, who=None):
    S = SETS[mode]
    frames = sorted(os.path.basename(f) for f in glob.glob(os.path.join(S["dir"], "*.jpg")))
    random.Random(5).shuffle(frames)
    if os.path.exists(S["assign"]):  # per-person lists; a name not in the assignment gets nothing
        mine = set(json.load(open(S["assign"])).get(who or "", []))
        frames = [f for f in frames if f in mine]
    return frames


def _labeled(who, path):
    done = set()
    if os.path.exists(path):
        for l in open(path):
            try:
                r = json.loads(l)
                if r.get("who") == who:
                    done.add(r["frame"])
            except Exception:
                pass
    return done


@app.route("/frame/<path:name>")
def frame(name):
    p = os.path.join(FRAMES, name)
    for S in SETS.values():
        if not os.path.exists(p):
            p = os.path.join(S["dir"], os.path.basename(name))
    return send_file(p, mimetype="image/jpeg") if os.path.exists(p) else Response("404", status=404)


@app.route("/next")
def nxt():
    who = request.args.get("who", "anon")
    mode = request.args.get("mode")
    audit = mode == "audit"
    if mode in SETS:
        frames = _verify_frames(mode, who)
        done = _labeled(who, SETS[mode]["out"]) & set(frames)
        todo = [f for f in frames if f not in done]
        return jsonify({"frame": todo[0] if todo else None, "done": len(done), "total": len(frames)})
    frames = _audit_frames() if audit else _label_frames()
    done = _labeled(who, AUDIT if audit else LABELS) & set(frames)
    todo = [f for f in frames if f not in done]
    return jsonify({"frame": todo[0] if todo else None, "done": len(done), "total": len(frames)})


@app.route("/save", methods=["POST"])
def save():
    d = request.get_json(force=True)
    mode = d.pop("mode", None)
    missing = _required(VERIFY_FIELDS if mode in SETS else FIELDS, SETS[mode]["cond"] if mode in SETS else {},
                        d.get("labels") or {})
    if missing or not d.get("frame"):  # never record a blank or partial answer (e.g. a double-click)
        return jsonify({"ok": False, "missing": missing}), 400
    if mode in SETS:
        d["ts"] = int(time.time())
        with open(SETS[mode]["out"], "a") as fh:
            fh.write(json.dumps(d) + "\n")
        return jsonify({"ok": True})
    audit = mode == "audit"
    d["ts"] = int(time.time())
    if audit:  # record the hidden degradation server-side so the annotator never sees it
        code, _, kind = d["frame"].rsplit(".", 1)[0].rpartition("_")
        d["code"], d["kind"] = code, kind
    with open(AUDIT if audit else LABELS, "a") as fh:
        fh.write(json.dumps(d) + "\n")
    return jsonify({"ok": True})


@app.route("/")
def index():
    return Response(page("label"), mimetype="text/html")


@app.route("/audit")
def audit_index():
    return Response(page("audit"), mimetype="text/html")


@app.route("/verify")
def verify_index():
    if "verify" not in SETS:
        return Response("verify mode not configured", status=404)
    return Response(page("verify"), mimetype="text/html")


@app.route("/incidents")
def incidents_index():
    if "incidents" not in SETS:
        return Response("incident labeling not configured", status=404)
    return Response(page("incidents"), mimetype="text/html")


PAGE = r"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>TrafficObs — %%TITLE%%</title>
<style>
:root{--bg:#0d1117;--card:#161b22;--line:#232b36;--ink:#e6edf3;--mut:#8b98a9;--accent:#f0a830;--good:#3fb950}
*{box-sizing:border-box}[hidden]{display:none!important}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,system-ui,sans-serif}
.wrap{max-width:900px;margin:0 auto;padding:18px}
.top{display:flex;align-items:center;gap:14px;margin-bottom:12px}
.who{margin-left:auto;color:var(--mut);font-size:13px}
input{background:var(--card);border:1px solid var(--line);color:var(--ink);border-radius:7px;padding:6px 9px}
img{width:100%;border-radius:10px;background:#000;display:block}
.field{margin:14px 0}.field b{display:block;margin-bottom:6px;font-size:13px;color:var(--mut);text-transform:uppercase;letter-spacing:.06em}
.hint{font-size:11px;color:var(--accent);font-weight:500;text-transform:none;letter-spacing:0}
.opts{display:flex;gap:8px;flex-wrap:wrap}
.opt{padding:9px 14px;border:1px solid var(--line);border-radius:9px;background:var(--card);cursor:pointer;font-weight:650}
.opt.sel{background:var(--accent);color:#1a1205;border-color:var(--accent)}
.bar{position:sticky;bottom:0;background:var(--bg);padding:12px 0;display:flex;gap:12px;align-items:center;border-top:1px solid var(--line);margin-top:16px}
button.save{background:var(--good);color:#04160b;border:0;border-radius:10px;font-weight:750;font-size:15px;padding:12px 22px;cursor:pointer}
button.save:disabled{opacity:.5}.prog{color:var(--mut)}
details.guide{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 14px;margin-bottom:12px;font-size:14px}
details.guide summary{cursor:pointer;color:var(--accent);font-weight:650}details.guide li{margin:3px 0}
.banner{background:var(--card);border:1px solid var(--accent);border-radius:10px;padding:10px 14px;margin-bottom:12px;font-size:14px}
</style></head><body><div class="wrap">
<div class="top"><b>TrafficObs %%TITLE%%</b><span class="prog" id="prog"></span>
  <span class="who">you: <input id="who" value="anon" size=8 onchange="load()"></span></div>
%%GUIDE%%%%BANNER%%<img id="img" alt="frame">
<div id="fields"></div>
<div class="banner" id="done" hidden></div>
<div class="bar" id="bar"><button class="save" id="save" onclick="save()" disabled>Save & next →</button>
  <span class="prog" id="msg"></span></div>
</div><script>
const MODE=%%MODE%%; const FIELDS=%%FIELDS%%; const COND=%%COND%%; const MULTI=new Set(['weather']); let cur=null, pick={};
function active(){let f={...FIELDS}; for(const k in COND){if(COND[k][pick[k]])Object.assign(f,COND[k][pick[k]]);} return f;}
const $=i=>document.getElementById(i);
function who(){return $('who').value||'anon'}
function render(){
  $('fields').innerHTML=Object.entries(active()).map(([f,opts])=>`<div class="field"><b>${f.replace('_',' ')}${MULTI.has(f)?' <span class=hint>select all that apply</span>':''}</b>
    <div class="opts">${opts.map(o=>`<span class="opt" onclick="sel('${f}','${o}')" id="o_${f}_${o}">${o}</span>`).join('')}</div></div>`).join('');
}
function sel(f,o){
  if(MULTI.has(f)){
    let arr=pick[f]||[];
    if(o==='not_visible'){arr=arr.includes('not_visible')?[]:['not_visible'];}
    else{arr=arr.filter(x=>x!=='not_visible');arr=arr.includes(o)?arr.filter(x=>x!==o):arr.concat(o);}
    if(arr.length)pick[f]=arr;else delete pick[f];
    for(const x of document.querySelectorAll('[id^="o_'+f+'_"]'))x.classList.remove('sel');
    (pick[f]||[]).forEach(v=>{const el=$('o_'+f+'_'+v);if(el)el.classList.add('sel');});
  }else{
    pick[f]=o;
    if(f in COND){const keep=new Set(Object.keys(active())); for(const k of Object.keys(pick)) if(!keep.has(k)) delete pick[k]; render();
      for(const [k,v] of Object.entries(pick)){const el=$('o_'+k+'_'+v); if(el) el.classList.add('sel');}}
    else{for(const x of document.querySelectorAll('[id^="o_'+f+'_"]'))x.classList.remove('sel');
    $('o_'+f+'_'+o).classList.add('sel');}
  }
  $('save').disabled=Object.keys(active()).some(k=>!pick[k]);}
async function load(){pick={};render();
  const j=await(await fetch('/next?mode='+MODE+'&who='+encodeURIComponent(who()))).json();
  $('prog').textContent=j.done+' / '+j.total+' labeled';
  const fin=!j.frame; $('img').hidden=fin; $('fields').hidden=fin; $('bar').hidden=fin; $('done').hidden=!fin;
  if(fin&&j.total===0&&(MODE==='verify'||MODE==='incidents')){$('done').innerHTML='<b>No images are assigned to the name \u201c'+who()+'\u201d.</b><br>Check the spelling of your name in the box above.';cur=null;return;}
  if(fin){$('done').innerHTML='<b>All '+j.total+' frames done — thank you, '+who()+'!</b><br>Your answers are saved. You can close this tab.';cur=null;return;}
  cur=j.frame;$('img').src='/frame/'+encodeURIComponent(j.frame);$('save').disabled=true;$('msg').textContent='';}
async function save(){if(!cur)return; $('save').disabled=true;
  const r=await fetch('/save',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({frame:cur,who:who(),labels:pick,mode:MODE})});
  if(!r.ok){$('msg').textContent='not saved: please answer every question';$('save').disabled=false;return;}
  $('msg').textContent='saved';load();}
render();load();
</script></body></html>"""

NATURAL_BANNER = ('<div class="banner"><b>Audit mode.</b> These are real traffic-camera images, some affected by '
                  'glare, darkness, rain, or haze. Label only what you can actually see in this image. If a field '
                  'can\'t be told from this image, pick not_visible.</div>')
MIXED_BANNER = ('<div class="banner"><b>Audit mode.</b> Some images are deliberately darkened, blurred, or partly '
                'blacked out; others are real camera images affected by glare, darkness, rain, or haze. Label '
                '<b>only what you can actually see in this image</b>. If a field can\'t be told from this image, pick '
                '<b>not_visible</b>.</div>')
AUDIT_BANNER = ('<div class="banner"><b>Audit mode.</b> Some images are deliberately darkened, blurred, or partly '
                'blacked out. Label <b>only what you can actually see in this image</b> — ignore anything you remember '
                'from earlier frames. If a field can\'t be told from this image, pick <b>not_visible</b>.</div>')


GUIDE = """<details class="guide"><summary>Labeling rules — read once before starting</summary><ul>
<li><b>congestion</b> — judge <b>spacing between vehicles</b> (a still frame can't show speed). <b>none</b>: few vehicles, wide gaps, no car close behind another. <b>light</b>: cars following one another with comfortable gaps. <b>moderate</b>: close spacing, cars bunched together. <b>heavy</b>: bumper-to-bumper, queued, or stopped. At night, use headlight spacing. <b>If the two directions differ, label the worse one.</b></li>
<li><b>vehicle count</b> — vehicles <b>on the roadway</b> (travel lanes, ramps, shoulders; moving or stopped), both directions. <b>Not</b> parking lots or off-road. Estimate when busy and pick the bucket.</li>
<li><b>incident</b> — crash, stalled vehicle, debris, emergency vehicles, or lane closure. Otherwise <b>no</b>.</li>
<li><b>severity</b> — <b>none</b> if no incident; <b>minor</b>: shoulder or one lane; <b>moderate</b>: several lanes; <b>major</b>: full closure.</li>
<li><b>weather</b> (all that apply) — conditions only: <b>clear</b> = no precipitation or fog (sky may be unseen at night); <b>wet</b> = wet pavement / reflections. Time of day goes in lighting, not here.</li>
<li><b>lighting</b> — <b>day</b>, <b>dusk</b> (dawn/dusk twilight), or <b>night</b>.</li>
<li><b>not_visible</b> — only when the image genuinely can\'t support any answer for that field.</li></ul></details>"""


VERIFY_GUIDE = """<div class="banner"><b>One question per image: is a traffic incident visible?</b><br>
An incident is a <b>crash</b>, a <b>stalled or disabled vehicle</b>, <b>debris</b> on the road, <b>emergency
vehicles</b> at a scene, or a <b>lane closure</b> (cones, a blocked lane). Answer <b>yes</b> only if you can see it
in this image, <b>no</b> if the road is visible and there is none, and <b>cant_tell</b> if the image is too dark, too
blurry, or the camera does not show enough of the road. Normal traffic or congestion alone is <b>no</b>.</div>"""


DETAIL_GUIDE = """<div class="banner"><b>When you answer yes,</b> three more questions appear:
<b>incident type</b> (pick the main one), <b>lanes blocked</b> (count lanes in the direction affected;
shoulder_only if nothing in a travel lane), and <b>position</b> in the image (left, center, right, or multiple).</div>"""


def page(mode):
    if mode in SETS:
        cond = SETS[mode]["cond"]
        return (PAGE.replace("%%FIELDS%%", json.dumps(VERIFY_FIELDS)).replace("%%COND%%", json.dumps(cond)).replace("%%MODE%%", json.dumps(mode))
                .replace("%%TITLE%%", "incident labeling" if mode == "incidents" else "incident check")
                .replace("%%BANNER%%", DETAIL_GUIDE if cond else "").replace("%%GUIDE%%", VERIFY_GUIDE))
    audit = mode == "audit"
    return (PAGE.replace("%%FIELDS%%", json.dumps(FIELDS)).replace("%%COND%%", "{}").replace("%%MODE%%", json.dumps(mode))
            .replace("%%TITLE%%", "audit" if audit else "labeling")
            .replace("%%BANNER%%", ((MIXED_BANNER if set(STANDALONE_KINDS) & set(DEGRADES) else NATURAL_BANNER) if STANDALONE_KINDS else AUDIT_BANNER) if audit else "").replace("%%GUIDE%%", GUIDE))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5003, threaded=True)
