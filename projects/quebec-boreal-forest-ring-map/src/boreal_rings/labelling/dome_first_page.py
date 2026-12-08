"""Blind labelling page for the dome-first test: canopy-height chips (10 R across, dot) of every dome and flat site
in seeded shuffled order under opaque names; the key stays in results/dome-first/key.json, never in the page. Usage:
dome_first_page.py fetch | page (from the data folder; page writes results/dome-first/label-page.html)."""

import base64
import csv
import io
import json
import math
import os
import sys
import time
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

from boreal_rings.dome_tests.dome_first_sites import OUT as SITES

SHUFFLE_SEED, PX, ACROSS_R = 20261215, 800, 10  # 5 R at 400 px read as blocks; amended before any label
CHIPS, KEY, PAGE = "results/dome-first/chips-10r", "results/dome-first/key.json", "results/dome-first/label-page.html"
WMS = "https://geoegl.msp.gouv.qc.ca/ws/mffpecofor.fcgi?service=WMS&version=1.3.0&request=GetMap&format=image/png"


def _key() -> list[dict]:
    rows = list(csv.DictReader(open(SITES)))
    order = np.random.default_rng(SHUFFLE_SEED).permutation(len(rows))
    return [dict(rows[int(i)], chip=f"k{n:03d}") for n, i in enumerate(order)]


def fetch() -> None:
    """Write the key and fetch each site's lidar canopy-height chip, skipping chips already on disk."""
    os.makedirs(CHIPS, exist_ok=True)
    key = _key()
    json.dump(key, open(KEY, "w"), indent=1)
    for k in key:
        path = f"{CHIPS}/{k['chip']}.png"
        if os.path.exists(path):
            continue
        lat, lon, half = float(k["lat"]), float(k["lon"]), ACROSS_R / 2 * float(k["r_m"]) / 1000
        dl, dx = half / 111.2, half / (111.2 * math.cos(math.radians(lat)))
        u = f"{WMS}&layers=lidar_mhc&styles=&crs=EPSG:4326&bbox={lat - dl},{lon - dx},{lat + dl},{lon + dx}"
        d = urllib.request.urlopen(f"{u}&width={PX}&height={PX}", timeout=180).read()
        if not d[:8] == b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"{k['chip']}: not a PNG")
        open(path, "wb").write(d)
        time.sleep(0.5)
    print(f"✅ {len(key)} chips in {CHIPS}")


def _jpeg(path: str) -> str:
    im = Image.open(path).convert("RGB")
    c = PX // 2
    ImageDraw.Draw(im).ellipse((c - 5, c - 5, c + 5, c + 5), outline=(0, 90, 255), width=3)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def page() -> None:
    """Write the self-contained page: chips in key order, verdicts kept in localStorage, CSV download."""
    items = [{"c": k["chip"], "img": _jpeg(f"{CHIPS}/{k['chip']}.png")} for k in json.load(open(KEY))]
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Ring or not: blind chips</title>
<style>body{{font:15px system-ui;margin:1em auto;max-width:620px}}img{{width:600px;height:600px;display:block}}
button{{font-size:15px;margin:.3em .3em 0 0;padding:.4em .8em}}.on{{outline:3px solid #0a5}}p{{margin:.4em 0}}</style>
<p>Is there a forest ring (a near-closed annulus of contrasting canopy) around the blue dot? Keys: 1 ring, 2 no ring,
3 unsure, ← → move.</p><p id="n"></p><img id="im"><div><button data-v="ring">1 Ring</button>
<button data-v="none">2 No ring</button><button data-v="unsure">3 Unsure</button></div>
<p><button id="prev">←</button><button id="next">→</button><button id="dl">Download CSV</button></p>
<script>const I={json.dumps(items)};const S="dome-first-v2";let m=JSON.parse(localStorage[S]||"{{}}"),i=0;
for(;i<I.length-1&&m[I[i].c];i++);
function show(){{im.src="data:image/jpeg;base64,"+I[i].img;const done=Object.keys(m).length;
n.textContent=`${{I[i].c}} · ${{i+1}} of ${{I.length}} · ${{done}} done`;
document.querySelectorAll("[data-v]").forEach(b=>b.className=m[I[i].c]==b.dataset.v?"on":"")}}
function set(v){{m[I[i].c]=v;localStorage[S]=JSON.stringify(m);if(i<I.length-1)i++;show()}}
document.querySelectorAll("[data-v]").forEach(b=>b.onclick=()=>set(b.dataset.v));
prev.onclick=()=>{{if(i)i--;show()}};next.onclick=()=>{{if(i<I.length-1)i++;show()}};
onkeydown=e=>{{const v={{"1":"ring","2":"none","3":"unsure"}}[e.key];if(v)set(v);
else if(e.key=="ArrowLeft")prev.onclick();else if(e.key=="ArrowRight")next.onclick()}};
dl.onclick=()=>{{const t="chip,verdict\\n"+I.filter(x=>m[x.c]).map(x=>x.c+","+m[x.c]).join("\\n");
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([t]));a.download="dome-first-labels.csv";
a.click()}};show()</script></html>"""
    open(PAGE, "w").write(html)
    print(f"✅ {len(items)} chips → {PAGE}")


if __name__ == "__main__":
    {"fetch": fetch, "page": page}[sys.argv[1]]()
