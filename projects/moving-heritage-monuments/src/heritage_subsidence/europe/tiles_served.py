"""List the 100 km EGMS L3 tiles (EPSG:3035 grid) touching land in the countries EGMS covers, from Natural Earth's
country outlines, then keep those the EGMS archive serves. Writes out/egms_tiles.txt, one tile id per line.
Needs EGMS_TOKEN, the Explorer download id; probes one tile a second, since faster gets 429s."""

import json
import os
import time
from pathlib import Path

import numpy as np
from requests import Session

from heritage_subsidence.hungary_cells import laea

OUTLINES = Path("out/countries.geojson")  # Natural Earth 1:50m admin 0, ISO code in "geo"
# Copernicus participating states and the western Balkans; Türkiye and Cyprus are probed rather than assumed.
COUNTRIES = {
    "al",
    "at",
    "ba",
    "be",
    "bg",
    "ch",
    "cy",
    "cz",
    "de",
    "dk",
    "ee",
    "es",
    "fi",
    "fr",
    "gb",
    "gr",
    "hr",
    "hu",
    "ie",
    "is",
    "it",
    "li",
    "lt",
    "lu",
    "lv",
    "me",
    "mk",
    "mt",
    "nl",
    "no",
    "pl",
    "pt",
    "ro",
    "rs",
    "se",
    "si",
    "sk",
    "tr",
    "xk",
    "ad",
    "mc",
    "sm",
    "va",
    "im",
    "je",
    "gg",
    "ax",
    "fo",
}
URL = "https://egms.land.copernicus.eu/insar-api/archive/download/EGMS_L3_{tile}_100km_U_2020_2025_1.zip"
STEP_DEG = 0.05


def _inside(lon: np.ndarray, *, lat: np.ndarray, ring: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1 = ring[:-1, 0], ring[:-1, 1], ring[1:, 0], ring[1:, 1]
    cross = ((y0[None] > lat[:, None]) != (y1[None] > lat[:, None])) & (
        lon[:, None] < (x1 - x0)[None] * (lat[:, None] - y0[None]) / np.where(y1 == y0, 1e-12, y1 - y0)[None] + x0[None]
    )
    return cross.sum(axis=1) % 2 == 1


def candidates() -> set[str]:
    """Return the tile ids whose square holds a land sample point of a covered country."""
    tiles: set[str] = set()
    for f in json.loads(OUTLINES.read_text())["features"]:
        if f["properties"]["geo"] not in COUNTRIES:
            continue
        g = f["geometry"]
        for poly in g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]:
            ring = np.asarray(poly[0], dtype=float)
            lo, la = np.meshgrid(
                np.arange(ring[:, 0].min(), ring[:, 0].max() + STEP_DEG, STEP_DEG),
                np.arange(ring[:, 1].min(), ring[:, 1].max() + STEP_DEG, STEP_DEG),
            )
            lo, la = lo.ravel(), la.ravel()
            keep = np.concatenate([_inside(lo[i : i + 20_000], lat=la[i : i + 20_000], ring=ring)
                                   for i in range(0, len(lo), 20_000)]) if len(lo) else np.array([], bool)  # fmt: skip
            pts_lon, pts_lat = np.concatenate([lo[keep], ring[:, 0]]), np.concatenate([la[keep], ring[:, 1]])
            x, y = laea(pts_lat, lon=pts_lon)
            tiles |= {f"E{int(e):02d}N{int(n):02d}" for e, n in zip(x // 100_000, y // 100_000, strict=True)}
    return tiles


def main() -> None:
    """Write out/egms_tiles.txt with every candidate tile the archive serves."""
    token, out = os.environ["EGMS_TOKEN"], Path("out/egms_tiles.txt")
    done = dict(line.split() for line in Path("out/egms_tiles_probe.txt").read_text().splitlines()) if Path(
        "out/egms_tiles_probe.txt"
    ).exists() else {}  # fmt: skip
    todo = sorted(candidates() - set(done))
    print(f"🛰️ {len(todo)} candidate tiles to probe, {len(done)} already probed")
    with Session() as s, Path("out/egms_tiles_probe.txt").open("a") as log:
        for tile in todo:
            while True:
                with s.get(URL.format(tile=tile), params={"id": token}, stream=True, timeout=60) as r:
                    if r.status_code != 429:
                        break
                time.sleep(30)
            if r.status_code not in (200, 404):
                raise RuntimeError(f"{tile}: HTTP {r.status_code}")
            log.write(f"{tile} {r.status_code}\n")
            log.flush()
            done[tile] = str(r.status_code)
            time.sleep(1)
    out.write_text("".join(f"{t}\n" for t, c in sorted(done.items()) if c == "200"))
    print(f"✅ {sum(c == '200' for c in done.values())} tiles served of {len(done)} probed")


if __name__ == "__main__":
    main()
