"""Draw the Siberia arm's 2.5 km views: seeded uniform centres in three West Siberian Plain boxes above 60° N (ArcticDEM
cover), kept only where Esri imagery is at least half as sharp as the Quebec views' median, so blurred tiles are not
rated. Usage: siberia_uniform_views.py OUT_JSON (views w000…, shuffled; each keeps its box)"""

import json
import random
import statistics
import sys
from pathlib import Path

from PIL import Image

from boreal_rings.sources import esri_imagery_views as sat_views

SEED, PER_BOX = 20261125, 32
BOXES = {  # (lat_min, lat_max, lon_min, lon_max): middle and northern taiga on lacustrine-alluvial plains
    "konda-ob": (60.0, 61.5, 66.0, 72.0),
    "surgut": (61.0, 63.0, 72.0, 78.0),
    "vakh": (60.0, 62.0, 80.0, 86.0),
}


def main(out: str) -> None:
    """Write PER_BOX sharp views per box to OUT_JSON and their images to data/sat/."""
    floor = statistics.median(sat_views._sharpness(Image.open(p)) for p in Path("data/sat").glob("m*.png")) / 2
    rng, views = random.Random(SEED), []
    for box, (la0, la1, lo0, lo1) in BOXES.items():
        kept = 0
        while kept < PER_BOX:
            lat, lon = round(rng.uniform(la0, la1), 5), round(rng.uniform(lo0, lo1), 5)
            img = sat_views.view(url=sat_views.URL, lat=lat, lon=lon)
            if sat_views._sharpness(img) < floor:
                continue
            views.append({"lat": lat, "lon": lon, "box": box, "img": img})
            kept += 1
    rng.shuffle(views)
    Path("data/sat").mkdir(exist_ok=True)
    for i, v in enumerate(views):
        v["view"] = f"w{i:03d}"
        v.pop("img").save(f"data/sat/{v['view']}.png")
    json.dump(views, open(out, "w"), indent=1)
    print(f"✅ {len(views)} views → {out}")


if __name__ == "__main__":
    main(out=sys.argv[1])
