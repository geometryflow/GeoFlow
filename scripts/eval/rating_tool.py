#!/usr/bin/env python3
"""Pairwise video rating tool for building a reward evaluation set.

Shows same-prompt videos from two different models side by side (blind,
randomized sides) and records which one the rater judges more consistent.
A fraction of pairs is duplicated with swapped sides to measure rater
self-consistency.  Stdlib only — no dependencies.

Usage:
    # 1. Build a pair manifest (150 pairs + 10% consistency duplicates)
    #    Cross-model, same prompt (round 1):
    python scripts/eval/rating_tool.py make-pairs --n 150 --out rating_pairs.json
    #    Within-model, same prompt, different seeds (round 2 — motion-matched,
    #    the GRPO-group setting):
    python scripts/eval/rating_tool.py make-pairs-within --n 150 --out pairs2.json

    # 2. Rate (then open http://localhost:7860 — over SSH:
    #    ssh -L 7860:localhost:7860 <host>)
    python scripts/eval/rating_tool.py serve --pairs rating_pairs.json \
        --out ratings.jsonl

    # 3. Summary + self-consistency
    python scripts/eval/rating_tool.py stats --pairs rating_pairs.json \
        --ratings ratings.jsonl

Keys: 1/← left better · 2/→ right better · t tie · s skip · u undo · space replay
"""
import argparse
import itertools
import json
import os
import random
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_ROOT = "/home/janackermann/Code/flow_grpo/generations"
DEFAULT_PROMPTS = "/home/janackermann/Code/flow_grpo/dataset/threed/eval_test.txt"
DEFAULT_SETS = ["vanilla_wan", "epipolar", "met3r_lora", "videoalign"]

# Within-model multi-seed sets: same model, same prompt, different init noise.
# "dirs":       <root>/<prompt_idx>/<seed>.mp4 with <root>/<prompt_idx>/prompt.txt
# "flat_noise": <root>/<prompt_idx>_noise<seed>.mp4 with <root>/prompts.json
WITHIN_SETS = {
    "wan_base": {"type": "dirs", "dir": "noise_samples"},
    "wan_base_complex": {"type": "dirs", "dir": "noise_samples_complex"},
    "cogvideox_base": {"type": "flat_noise", "dir": "cogvideox_final_eval_base_5samples"},
    # Wan 1.3B on 50 geometry-stress prompts (eval_data/geo_hard_prompts.txt),
    # 5 seeds each — prompts distilled from Jan's decisive round-1/2 pairs.
    "wan_geo_hard": {"type": "flat_noise", "dir": "wan_geo_hard"},
    "wan14b_geo_hard": {"type": "flat_noise", "dir": "wan14b_geo_hard"},
    "wan14b_geo_hard_480p": {"type": "flat_noise", "dir": "wan14b_geo_hard_480p"},
}


# ============================================================== make-pairs

def make_pairs(args):
    prompts = open(args.prompts).read().splitlines()
    combos = list(itertools.combinations(args.sets, 2))
    rng = random.Random(args.seed)

    pairs, used = [], set()
    attempts = 0
    while len(pairs) < args.n and attempts < args.n * 50:
        attempts += 1
        combo = combos[len(pairs) % len(combos)]
        p = rng.randrange(len(prompts))
        if (p, combo) in used:
            continue
        paths = {s: os.path.join(args.video_root, s, f"{p}.mp4") for s in combo}
        if not all(os.path.isfile(v) for v in paths.values()):
            continue
        used.add((p, combo))
        a, b = combo if rng.random() < 0.5 else combo[::-1]
        pairs.append({
            "id": f"pair{len(pairs):04d}",
            "prompt_idx": p,
            "prompt": prompts[p],
            "left": {"set": a, "path": paths[a]},
            "right": {"set": b, "path": paths[b]},
            "dup_of": None,
        })

    # Consistency duplicates: same pair, sides swapped, inserted at random
    # later positions so the rater does not see them back to back.
    ndup = _insert_dups(pairs, args.dup_frac, rng)

    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": args.seed,
        "video_root": args.video_root,
        "sets": args.sets,
        "pairs": pairs,
    }
    with open(args.out, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"{len(pairs)} pairs ({ndup} consistency duplicates) -> {args.out}")


def _insert_dups(pairs, dup_frac, rng):
    """Append swapped-side duplicates at random later positions."""
    ndup = round(len(pairs) * dup_frac)
    for i, src in enumerate(rng.sample(pairs, ndup)):
        dup = {
            "id": f"dup{i:04d}",
            "prompt_idx": src["prompt_idx"],
            "prompt": src["prompt"],
            "left": src["right"],
            "right": src["left"],
            "dup_of": src["id"],
        }
        pos = rng.randrange(pairs.index(src) + 1, len(pairs) + 1)
        pairs.insert(pos, dup)
    return ndup


def _discover_within(root, spec):
    """Return {prompt_key: (prompt_text, [video paths])} for one model set."""
    import glob as _glob
    base = os.path.join(root, spec["dir"])
    groups = {}
    if spec["type"] == "dirs":
        for d in sorted(os.listdir(base)):
            pdir = os.path.join(base, d)
            ptxt = os.path.join(pdir, "prompt.txt")
            vids = sorted(_glob.glob(os.path.join(pdir, "*.mp4")))
            if os.path.isfile(ptxt) and len(vids) >= 2:
                groups[d] = (open(ptxt).read().strip(), vids)
    elif spec["type"] == "flat_noise":
        prompts = json.load(open(os.path.join(base, "prompts.json")))
        by_idx = {}
        for v in sorted(_glob.glob(os.path.join(base, "*_noise*.mp4"))):
            idx = os.path.basename(v).split("_noise")[0]
            by_idx.setdefault(idx, []).append(v)
        for idx, vids in by_idx.items():
            if len(vids) >= 2:
                prompt = prompts.get(os.path.basename(vids[0]), "")
                groups[idx] = (prompt, sorted(vids))
    return groups


def make_pairs_within(args):
    rng = random.Random(args.seed)
    sets = {name: _discover_within(args.video_root, spec)
            for name, spec in WITHIN_SETS.items() if name in args.sets}
    for name, groups in sets.items():
        print(f"{name}: {len(groups)} prompts with >=2 seeds")

    names = [n for n in sets if sets[n]]
    pairs, used = [], set()
    attempts = 0
    while len(pairs) < args.n and attempts < args.n * 50:
        attempts += 1
        name = names[len(pairs) % len(names)]
        groups = sets[name]
        pkey = rng.choice(list(groups))
        prompt, vids = groups[pkey]
        a, b = rng.sample(vids, 2)
        sig = (name, pkey, tuple(sorted((a, b))))
        if sig in used:
            continue
        used.add(sig)
        pairs.append({
            "id": f"pair{len(pairs):04d}",
            "prompt_idx": pkey,
            "prompt": prompt,
            "left": {"set": name, "path": a},
            "right": {"set": name, "path": b},
            "dup_of": None,
        })

    ndup = _insert_dups(pairs, args.dup_frac, rng)
    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": args.seed,
        "video_root": args.video_root,
        "sets": list(names),
        "mode": "within-model",
        "pairs": pairs,
    }
    with open(args.out, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"{len(pairs)} within-model pairs ({ndup} consistency duplicates) -> {args.out}")


# ============================================================== serve

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Reward eval rating</title>
<style>
body{font-family:system-ui,sans-serif;background:#111;color:#ddd;margin:0;padding:16px}
#prompt{max-width:1340px;margin:8px auto;font-size:15px;color:#aaa}
#videos{display:flex;gap:12px;justify-content:center}
.side{text-align:center}
video{width:660px;max-width:46vw;background:#000;border-radius:6px}
.label{font-size:20px;margin:6px;color:#888}
#buttons{text-align:center;margin-top:12px}
button{font-size:15px;margin:0 6px;padding:8px 18px;border-radius:6px;border:1px solid #444;
background:#222;color:#ddd;cursor:pointer}
button:hover{background:#333}
#progress{text-align:center;color:#666;margin-top:10px;font-size:13px}
#instr{max-width:1340px;margin:0 auto 6px;color:#777;font-size:13px}
#done{text-align:center;font-size:24px;margin-top:80px}
</style></head><body>
<div id="instr"><b>Which video is more physically / geometrically consistent?</b>
Judge the stability of the 3D scene: no warping, morphing, or objects changing
shape/identity. Ignore aesthetics, resolution, and prompt adherence.
<b>Pure brightness flicker / color pumping does NOT count</b> — if the only
difference is flicker, rate tie. Keys: <b>1/&larr;</b> left &middot;
<b>2/&rarr;</b> right &middot; <b>t</b> tie &middot; <b>s</b> skip &middot;
<b>u</b> undo &middot; <b>space</b> replay</div>
<div id="prompt"></div>
<div id="videos">
  <div class="side"><div class="label">1 &mdash; left</div><video id="v0" autoplay loop muted></video></div>
  <div class="side"><div class="label">2 &mdash; right</div><video id="v1" autoplay loop muted></video></div>
</div>
<div id="buttons">
  <button onclick="rate('left')">1: left better</button>
  <button onclick="rate('tie')">t: tie</button>
  <button onclick="rate('right')">2: right better</button>
  <button onclick="rate('skip')">s: skip</button>
  <button onclick="undo()">u: undo</button>
</div>
<div id="progress"></div>
<div id="done" style="display:none">All pairs rated &mdash; thank you! 🎉</div>
<script>
let cur = null;
async function load(){
  const r = await fetch('/api/next'); const d = await r.json();
  document.getElementById('progress').textContent = d.rated + ' / ' + d.total + ' rated';
  if(d.done){ document.getElementById('videos').style.display='none';
    document.getElementById('buttons').style.display='none';
    document.getElementById('prompt').style.display='none';
    document.getElementById('done').style.display='block'; cur=null; return; }
  document.getElementById('videos').style.display='flex';
  document.getElementById('buttons').style.display='block';
  document.getElementById('prompt').style.display='block';
  document.getElementById('done').style.display='none';
  cur = d.pair;
  document.getElementById('prompt').textContent = cur.prompt;
  document.getElementById('v0').src = '/video/' + cur.id + '/left';
  document.getElementById('v1').src = '/video/' + cur.id + '/right';
}
async function rate(choice){
  if(!cur) return;
  await fetch('/api/rate', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({pair_id: cur.id, choice: choice})});
  load();
}
async function undo(){
  await fetch('/api/undo', {method:'POST'}); load();
}
document.addEventListener('keydown', e=>{
  if(e.key==='1'||e.key==='ArrowLeft') rate('left');
  else if(e.key==='2'||e.key==='ArrowRight') rate('right');
  else if(e.key==='t') rate('tie');
  else if(e.key==='s') rate('skip');
  else if(e.key==='u') undo();
  else if(e.key===' '){ e.preventDefault();
    for(const id of ['v0','v1']){ const v=document.getElementById(id); v.currentTime=0; v.play(); } }
});
load();
</script></body></html>"""


def serve(args):
    manifest = json.load(open(args.pairs))
    pairs = manifest["pairs"]
    by_id = {p["id"]: p for p in pairs}
    root = os.path.realpath(manifest["video_root"])

    rated = []
    if os.path.exists(args.out):
        with open(args.out) as f:
            rated = [json.loads(line) for line in f if line.strip()]
        print(f"Resuming: {len(rated)} existing ratings in {args.out}")
    rated_ids = {r["pair_id"] for r in rated}

    def next_pair():
        for p in pairs:
            if p["id"] not in rated_ids:
                return p
        return None

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                body = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/next":
                p = next_pair()
                self._json({
                    "done": p is None,
                    "rated": len(rated_ids),
                    "total": len(pairs),
                    "pair": None if p is None else
                        {"id": p["id"], "prompt": p["prompt"]},
                })
            elif self.path.startswith("/video/"):
                m = re.match(r"^/video/([\w-]+)/(left|right)$", self.path)
                p = by_id.get(m.group(1)) if m else None
                if p is None:
                    self.send_error(404)
                    return
                path = os.path.realpath(p[m.group(2)]["path"])
                if not path.startswith(root) or not os.path.isfile(path):
                    self.send_error(404)
                    return
                self._stream(path)
            else:
                self.send_error(404)

        def _stream(self, path):
            size = os.path.getsize(path)
            rng_hdr = self.headers.get("Range")
            start, end = 0, size - 1
            if rng_hdr:
                m = re.match(r"bytes=(\d*)-(\d*)", rng_hdr)
                if m:
                    start = int(m.group(1) or 0)
                    end = min(int(m.group(2) or size - 1), size - 1)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            length = end - start + 1
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            with open(path, "rb") as f:
                f.seek(start)
                try:
                    self.wfile.write(f.read(length))
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def do_POST(self):
            if self.path == "/api/rate":
                n = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(n))
                p = by_id.get(data.get("pair_id"))
                if p is None or data.get("choice") not in ("left", "right", "tie", "skip"):
                    self._json({"error": "bad request"}, 400)
                    return
                rec = {
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "pair_id": p["id"],
                    "dup_of": p["dup_of"],
                    "prompt_idx": p["prompt_idx"],
                    "left_set": p["left"]["set"],
                    "right_set": p["right"]["set"],
                    "left_path": p["left"]["path"],
                    "right_path": p["right"]["path"],
                    "choice": data["choice"],
                }
                rated.append(rec)
                rated_ids.add(p["id"])
                with open(args.out, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                self._json({"ok": True})
            elif self.path == "/api/undo":
                if rated:
                    last = rated.pop()
                    rated_ids.discard(last["pair_id"])
                    with open(args.out, "w") as f:
                        for r in rated:
                            f.write(json.dumps(r) + "\n")
                self._json({"ok": True})
            else:
                self.send_error(404)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Rating {len(pairs)} pairs, output -> {args.out}")
    print(f"Open http://localhost:{args.port}  "
          f"(remote: ssh -L {args.port}:localhost:{args.port} <host>)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


# ============================================================== stats

def stats(args):
    manifest = json.load(open(args.pairs))
    by_id = {p["id"]: p for p in manifest["pairs"]}
    ratings = [json.loads(line) for line in open(args.ratings) if line.strip()]
    by_pair = {r["pair_id"]: r for r in ratings}

    counts = {}
    wins = {}
    for r in ratings:
        counts[r["choice"]] = counts.get(r["choice"], 0) + 1
        if r["choice"] in ("left", "right"):
            winner = r[f"{r['choice']}_set"]
            loser = r["right_set" if r["choice"] == "left" else "left_set"]
            wins.setdefault(winner, [0, 0])[0] += 1
            wins.setdefault(loser, [0, 0])[1] += 1
    print(f"{len(ratings)}/{len(by_id)} rated — choices: {counts}")
    print("\nWin rates (decisive pairs only):")
    for s, (w, l) in sorted(wins.items(), key=lambda kv: -kv[1][0] / max(1, sum(kv[1]))):
        print(f"  {s:14s} {w:3d}W {l:3d}L  ({w / max(1, w + l):.0%})")

    # Self-consistency on swapped duplicates
    mirror = {"left": "right", "right": "left", "tie": "tie", "skip": "skip"}
    agree = total = 0
    for r in ratings:
        if r["dup_of"] and r["dup_of"] in by_pair:
            orig = by_pair[r["dup_of"]]
            if "skip" in (r["choice"], orig["choice"]):
                continue
            total += 1
            agree += mirror[r["choice"]] == orig["choice"]
    if total:
        print(f"\nSelf-consistency on {total} swapped duplicates: {agree}/{total} "
              f"({agree / total:.0%})")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    mp = sub.add_parser("make-pairs")
    mp.add_argument("--n", type=int, default=150)
    mp.add_argument("--out", default="rating_pairs.json")
    mp.add_argument("--seed", type=int, default=0)
    mp.add_argument("--dup-frac", type=float, default=0.1)
    mp.add_argument("--video-root", default=DEFAULT_ROOT)
    mp.add_argument("--prompts", default=DEFAULT_PROMPTS)
    mp.add_argument("--sets", nargs="+", default=DEFAULT_SETS)

    mw = sub.add_parser("make-pairs-within",
                        help="same model, same prompt, different seeds")
    mw.add_argument("--n", type=int, default=150)
    mw.add_argument("--out", default="rating_pairs_within.json")
    mw.add_argument("--seed", type=int, default=0)
    mw.add_argument("--dup-frac", type=float, default=0.1)
    mw.add_argument("--video-root", default=DEFAULT_ROOT)
    mw.add_argument("--sets", nargs="+", default=list(WITHIN_SETS))

    sv = sub.add_parser("serve")
    sv.add_argument("--pairs", default="rating_pairs.json")
    sv.add_argument("--out", default="ratings.jsonl")
    sv.add_argument("--port", type=int, default=7860)
    sv.add_argument("--host", default="127.0.0.1")

    st = sub.add_parser("stats")
    st.add_argument("--pairs", default="rating_pairs.json")
    st.add_argument("--ratings", default="ratings.jsonl")

    args = ap.parse_args()
    {"make-pairs": make_pairs, "make-pairs-within": make_pairs_within,
     "serve": serve, "stats": stats}[args.cmd](args)


if __name__ == "__main__":
    main()
