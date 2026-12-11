"""Download into dl/eu/ the vertical Ortho tiles the archive serves (out/egms_tiles.txt) that lie within the ring's
reach of a Wikidata register point, skipping tiles already in dl/series/. Stops after BATCH_S so each run
stays short; rerun until it reports nothing left. Needs EGMS_TOKEN, the Explorer download id."""

import csv
import os
import time
from pathlib import Path

import numpy as np
from requests import Session

from heritage_subsidence.europe.tiles_served import URL
from heritage_subsidence.hungary_cells import laea
from heritage_subsidence.hungary_relative_ranking import OUTER_M

DL = Path("dl/eu")
HAVE = ("dl/series",)
BATCH_S = 25 * 60


def needed() -> list[str]:
    """Return the served tiles holding a register point or its ring, minus tiles already on disk."""
    with Path("dl/wikidata/points.csv").open() as fh:
        pts = list(csv.DictReader(fh))
    x, y = laea(np.array([float(p["lat"]) for p in pts]), lon=np.array([float(p["lon"]) for p in pts]))
    tiles = {
        f"E{int(e):02d}N{int(n):02d}"
        for dx in (-OUTER_M, 0, OUTER_M)
        for dy in (-OUTER_M, 0, OUTER_M)
        for e, n in zip((x + dx) // 100_000, (y + dy) // 100_000, strict=True)
    }
    served = set(Path("out/egms_tiles.txt").read_text().split())
    have = {z.name.split("_")[2] for d in HAVE for z in Path(d).glob("EGMS_L3_*_100km_U_2020_2025_1.zip")}
    return sorted((tiles & served) - have)


def main() -> None:
    """Fetch the next batch of needed tiles, one at a time, into DL."""
    DL.mkdir(exist_ok=True)
    todo = [t for t in needed() if not (DL / Path(URL.format(tile=t)).name).exists()]
    print(f"🛰️ {len(todo)} tiles left to fetch")
    start, got = time.monotonic(), 0
    with Session() as s:
        for tile in todo:
            if time.monotonic() - start > BATCH_S:
                break
            dest = DL / Path(URL.format(tile=tile)).name
            part = dest.with_suffix(".part")
            while True:
                with s.get(
                    URL.format(tile=tile), params={"id": os.environ["EGMS_TOKEN"]}, stream=True, timeout=120
                ) as r:
                    if r.status_code == 429:
                        time.sleep(30)
                        continue
                    r.raise_for_status()
                    with part.open("wb") as f:
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
                    break
            part.rename(dest)
            got += 1
    print(f"✅ fetched {got}; {len(todo) - got} left")


if __name__ == "__main__":
    main()
