"""Fetch Rijkswaterstaat's NAP benchmarks within 3.2 km of each Dutch flag in out/flag_vetting.csv, with every levelled
height in the NAP history table (CC0), into dl/nap/points.csv and dl/nap/heights.csv.
Run from the probe folder; `--bbox XMIN YMIN XMAX YMAX` (RD metres) fetches one box instead, for testing."""

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
from pyproj import Transformer

WFS = "https://geo.rijkswaterstaat.nl/services/ogc/gdr/{svc}/ows"
LAYERS = ("nap:punten_actueel", "nap:punten_historisch", "nap:punten_vervallen")
REACH_M = 3200  # the vetting ring's 3 km outer edge plus the cell
OUT = Path("dl/nap")


# GeoServer WFS 2.0 GetFeature as GeoJSON; the service answers 503 intermittently, so retry.
def _get(svc: str, **params: str) -> list[dict]:
    q = {"service": "WFS", "version": "2.0.0", "request": "GetFeature", "outputFormat": "application/json"} | params
    url = WFS.format(svc=svc) + "?" + urllib.parse.urlencode(q)
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                return [f["properties"] for f in json.load(r)["features"]]
        except OSError, json.JSONDecodeError:
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"WFS kept failing: {url}")


def _points(*, boxes: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    rows = []
    for layer in LAYERS:
        for b in boxes:
            bbox = ",".join(f"{v:.0f}" for v in b) + ",EPSG:28992"
            rows += [p | {"layer": layer.split("_")[-1]} for p in _get("nap", typeNames=layer, bbox=bbox)]
    keep = ["puntnummer", "x_rd", "y_rd", "layer", "type", "omschrijving", "adres"]
    return pd.DataFrame(rows, columns=pd.Index(keep)).drop_duplicates("puntnummer")


def _heights(*, ids: list[str]) -> pd.DataFrame:
    rows = []
    for i in range(0, len(ids), 150):
        quoted = ",".join(f"'{p}'" for p in ids[i : i + 150])
        rows += _get("nap_tabel", typeNames="nap_tabel:nap_historie_tabel", cql_filter=f"puntnummer IN ({quoted})")
    return pd.DataFrame(rows)


def main() -> None:
    """Write dl/nap/points.csv and dl/nap/heights.csv."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbox", nargs=4, type=float)
    a = ap.parse_args()
    if a.bbox:
        boxes = [tuple(a.bbox)]
    else:
        f = pd.read_csv("out/flag_vetting.csv").query("country == 'nl'")
        x, y = Transformer.from_crs(4326, 28992, always_xy=True).transform(f["lon"].to_numpy(), f["lat"].to_numpy())
        boxes = [(px - REACH_M, py - REACH_M, px + REACH_M, py + REACH_M) for px, py in zip(x, y, strict=True)]
    pts = _points(boxes=boxes)
    hs = _heights(ids=pts["puntnummer"].tolist())
    OUT.mkdir(parents=True, exist_ok=True)
    pts.to_csv(OUT / "points.csv", index=False)
    hs.to_csv(OUT / "heights.csv", index=False)
    print(f"{len(pts)} benchmarks, {len(hs)} levelled heights")


if __name__ == "__main__":
    main()
