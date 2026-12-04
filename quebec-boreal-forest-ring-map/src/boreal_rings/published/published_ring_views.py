"""Rating views of the published rings: one 2.5 km lidar view per drilled ring and a 3x3 block per sampled OGS Fig. 21.3
dot in Ontario's lidar box (the dots sit ±3 km off), on lidar_confirm_page.py's page, every view starting unsure.
`place` writes data/new-views-published.json; then ontario_block_views.py fetch and colour it; `page` builds
data/lidar-review-published/review.html. Run from the probe folder.

"""

import ast
import csv
import json
import math
import os
import random
import sys

from PIL import Image

from boreal_rings.views.ontario_block_views import BOX, HALF_KM, N

VIEWS, OUT = "data/new-views-published.json", "data/lidar-review-published"
PUB = "results/published-sets.csv"
PER_CLASS, SEED = 4, 20261203
M_PER_PX = 2 * HALF_KM * 1000 / N


def _shift(lat: float, *, lon: float, dx_km: float, dy_km: float) -> tuple[float, float]:
    return round(lat + dy_km / 111.2, 5), round(lon + dx_km / (111.2 * math.cos(math.radians(lat))), 5)


def place() -> None:
    """Write the drilled-ring views and the 3x3 blocks around PER_CLASS sampled dots per size class."""
    pub = list(csv.DictReader(open(PUB)))
    rows: list[dict] = []
    for p in pub:
        if p["source"] == "Brauneder 2012":
            name = "d" + "".join(w[:5] for w in p["id"].replace(".", "").split())
            r = round(float(p["d_m"]) / 2 / M_PER_PX)
            note = f"drilled ring {p['id']}, {p['d_m']} m (Brauneder 2012); yellow circle: its published size"
            rows.append({"view": name, "lat": float(p["lat"]), "lon": float(p["lon"]), "note": note, "ring": r})
    ogs = [p for p in pub if p["source"].endswith("21.3")]
    ogs = [p for p in ogs if BOX[0] <= float(p["lat"]) <= BOX[1] and BOX[2] <= float(p["lon"]) <= BOX[3]]
    rng = random.Random(SEED)
    for cls in ("0-199", "200-499", "500-799", "800-999", "1000-2000"):
        dots = [p for p in ogs if p["d_class"] == cls]
        for p in rng.sample(dots, min(PER_CLASS, len(dots))):
            for k, (dy, dx) in enumerate((dy, dx) for dy in (1, 0, -1) for dx in (-1, 0, 1)):
                lat, lon = _shift(float(p["lat"]), lon=float(p["lon"]), dx_km=dx * 2 * HALF_KM, dy_km=dy * 2 * HALF_KM)
                note = f"OGS dot {p['id']}, class {cls} m, view {k + 1} of 9" + (" (dot at centre)" if k == 4 else "")
                rows.append({"view": f"{p['id']}-{k + 1}", "lat": lat, "lon": lon, "note": note, "centre": k == 4})
    json.dump(rows, open(VIEWS, "w"), indent=1)
    print(f"✅ {len(rows)} views")


def page() -> None:
    """Build the rating page from the fetched views with lidar_confirm_page.py's page template."""
    tree = ast.parse(open("src/boreal_rings/labelling/lidar_confirm_page.py").read())
    tpl = next(
        str(n.value.value)
        for n in tree.body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PAGE" and isinstance(n.value, ast.Constant)
    )
    os.makedirs(f"{OUT}/img", exist_ok=True)
    views = []
    for v in json.load(open(VIEWS)):
        has = os.path.exists(f"data/lidar-h/{v['view']}.png")
        if has:
            Image.open(f"data/lidar-h/{v['view']}.png").convert("L").save(f"{OUT}/img/{v['view']}h.jpg", quality=88)
            Image.open(f"data/lidar/{v['view']}.png").convert("RGB").save(f"{OUT}/img/{v['view']}c.jpg", quality=85)
        rings = [[N // 2, N // 2, v["ring"], "maybe"]] if "ring" in v else []
        verdict = "unsure" if has else "nodata"
        centre = v.get("centre", "ring" in v)
        views.append({"dot": v["view"], "lat": v["lat"], "lon": v["lon"], "note": v["note"], "centre": centre,
                      "verdict": verdict, "rings": rings})  # fmt: skip
    pink = (
        '<li><span class="sw dot"></span> <b>Pink dot:</b> the published position, drawn only on the view it falls in'
        " (a drilled ring, or the centre view 5 of an OGS block). OGS Fig. 21.3 dots are digitised from a"
        " province-wide map and are about ±3 km off, so the ring the dot stands for may be in any of its nine views,"
        " or outside them.</li>\n"
    )
    html = (
        tpl.replace("%N%", str(len(views)))
        .replace("%VIEWS%", json.dumps(views))
        .replace("%HALF%", str(HALF_KM))
        .replace("%NPX%", str(N))
        .replace("%CSV%", "ring-published")
        .replace("%OUT%", os.path.basename(OUT))
        .replace("<b>${v.dot}</b>", "<b>${v.dot}</b> ${v.note}")
        .replace('<div class="d"></div>', "${v.centre?'<div class=\"d\"></div>':''}")
        .replace("v.his?'you, first pass':'Claude'", "v.his?'you, first pass':'start'")
    )
    html = html.replace("Ring calls, ", "Published rings, ")
    start = html.index('<li><span class="sw dot">')
    html = html[:start] + pink + html[html.index("</li>\n", start) + 6 :]
    html = html.replace(
        "<b>How to read each view</b>",
        "<b>No calls are made here:</b> every view starts unsure; draw each ring you see, or press No ring."
        " Views run in block order, 1–9 left to right from the north-west.<br><b>How to read each view</b>",
    )
    open(f"{OUT}/review.html", "w").write(html)
    print(f"✅ {len(views)} views, {sum(v['verdict'] != 'nodata' for v in views)} with lidar → {OUT}/review.html")


if __name__ == "__main__":
    {"place": place, "page": page}[sys.argv[1]]()
