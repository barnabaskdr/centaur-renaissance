"""Measure Hungarian maize patch sizes on the JRC EU crop map and price MON 810 per patch (probe.md, amendment
2026-12-10c): the share of maize area whose patch could pay, as an upper bound since touching fields merge.
Usage: lab.py run hungary-gm-crops-net-benefit gmo_ban.maize_layout
"""

import itertools
import json
import math
import ssl
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import certifi
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import Window, from_bounds
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from gmo_ban.outbreak_years import BUFFER_M, REFUGE, SHARES, S, gain

BASE = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/EUCROPMAP"
MAPS = {2018: f"{BASE}/2018/EUCROPMAP_2018.tif", 2022: f"{BASE}/2022/EU_CropMap_22_v1_stratum_EU27-HR.tif"}
BORDER = "https://gisco-services.ec.europa.eu/distribution/v2/countries/distribution/HU-region-01m-3035-2020.geojson"
EUROSTAT = (
    "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/apro_cpsh1"
    "?geo=HU&crops=C1500&crops=G3000&strucpro=AR_THS_HA&time=2018&time=2022"
)
MAIZE = 216
MARGIN_M = 5000
BLOCK = 4096
PX_HA = 0.01
VOID_OFF = 0.30
CONN = {4: ndimage.generate_binary_structure(2, 1), 8: ndimage.generate_binary_structure(2, 2)}
SHOWN = (1.0, 0.34, 0.23)
CTX = ssl.create_default_context(cafile=certifi.where())


@dataclass(slots=True)
class _Acc:
    tot: list[np.ndarray] = field(default_factory=list)
    hu: list[np.ndarray] = field(default_factory=list)
    edges: dict[tuple[int, int], tuple[np.ndarray, ...]] = field(default_factory=dict)
    n: int = 0


def _fetch(*, url: str, dest: Path) -> bytes:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120, context=CTX) as r:
            dest.write_bytes(r.read())
    return dest.read_bytes()


def border() -> list[dict]:
    """Return Hungary's GISCO 2020 boundary geometries in EPSG:3035, checked to lie in its plausible extent."""
    doc = json.loads(_fetch(url=BORDER, dest=Path("dl/HU-region-01m-3035-2020.geojson")))
    geoms = [f["geometry"] for f in doc["features"]]
    xs, ys = _coords(geoms=geoms)
    if not (4.7e6 < min(xs) < max(xs) < 5.4e6 and 2.5e6 < min(ys) < max(ys) < 3.0e6):
        raise SystemExit("border outside Hungary's EPSG:3035 extent")
    return geoms


def _coords(*, geoms: list[dict]) -> tuple[list[float], list[float]]:
    pts = [p for g in geoms for poly in _polys(geom=g) for ring in poly for p in ring]
    return [float(p[0]) for p in pts], [float(p[1]) for p in pts]


def _polys(*, geom: dict) -> list:
    return geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]


def eurostat_area() -> dict[int, float]:
    """Return Eurostat's grain plus green maize area in Hungary, ha, by year."""
    doc = json.loads(_fetch(url=EUROSTAT, dest=Path("dl/eurostat_apro_cpsh1_hu_maize.json")))
    dims, sizes = doc["id"], doc["size"]
    tindex = doc["dimension"]["time"]["category"]["index"]
    out: dict[int, float] = {}
    for flat, v in doc["value"].items():
        idx, rest = [], int(flat)
        for s in reversed(sizes):
            idx.append(rest % s)
            rest //= s
        pos = dict(zip(dims, reversed(idx), strict=True))
        year = next(int(t) for t, i in tindex.items() if i == pos["time"])
        if not 10 <= float(v) <= 5000:
            raise SystemExit(f"Eurostat value {v} outside 10-5000 thousand ha")
        out[year] = out.get(year, 0.0) + float(v) * 1000
    return out


def label_year(*, url: str, geoms: list[dict]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Return, per connectivity, each patch's total pixels and its pixels inside Hungary."""
    xs, ys = _coords(geoms=geoms)
    env = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MAX_RETRY": "8", "GDAL_HTTP_RETRY_DELAY": "10"}
    with rasterio.Env(**env), rasterio.open(f"/vsicurl/{url}") as src:
        w = from_bounds(
            min(xs) - MARGIN_M, min(ys) - MARGIN_M, max(xs) + MARGIN_M, max(ys) + MARGIN_M, transform=src.transform
        )
        col0, row0 = int(w.col_off), int(w.row_off)
        ncol, nrow = math.ceil(w.width), math.ceil(w.height)
        nbi, nbj = math.ceil(nrow / BLOCK), math.ceil(ncol / BLOCK)
        acc = {c: _Acc() for c in CONN}
        for bi, bj in itertools.product(range(nbi), range(nbj)):
            r, c0 = row0 + bi * BLOCK, col0 + bj * BLOCK
            win = Window.from_slices(
                rows=(r, r + min(BLOCK, nrow - bi * BLOCK)), cols=(c0, c0 + min(BLOCK, ncol - bj * BLOCK))
            )
            maize = src.read(1, window=win) == MAIZE
            inside = geometry_mask(geoms, out_shape=maize.shape, transform=src.window_transform(win), invert=True)
            for c, st in CONN.items():
                a = acc[c]
                lab, n = ndimage.label(maize, structure=st)
                lab = np.where(lab > 0, lab + a.n, 0)
                a.tot.append(np.bincount(lab.ravel(), minlength=a.n + n + 1)[a.n + 1 :])
                a.hu.append(np.bincount(lab[inside], minlength=a.n + n + 1)[a.n + 1 :])
                a.edges[bi, bj] = (lab[0].copy(), lab[-1].copy(), lab[:, 0].copy(), lab[:, -1].copy())
                a.n += n
            print(f"block {bi * nbj + bj + 1} of {nbi * nbj}: maize px {int(maize.sum())}", flush=True)
    return {c: _merge(acc=acc[c], conn=c) for c in CONN}


def _merge(*, acc: _Acc, conn: int) -> tuple[np.ndarray, np.ndarray]:
    pairs = []
    for (bi, bj), (_top, bottom, _left, right) in acc.edges.items():
        if (bi, bj + 1) in acc.edges:
            nl = acc.edges[bi, bj + 1][2]
            pairs += _touch(a=right, b=nl, diagonal=conn == 8)
        if (bi + 1, bj) in acc.edges:
            nt = acc.edges[bi + 1, bj][0]
            pairs += _touch(a=bottom, b=nt, diagonal=conn == 8)
        if conn == 8 and (bi + 1, bj + 1) in acc.edges:
            pairs += _touch(a=bottom[-1:], b=acc.edges[bi + 1, bj + 1][0][:1], diagonal=False)
        if conn == 8 and (bi + 1, bj - 1) in acc.edges:
            pairs += _touch(a=bottom[:1], b=acc.edges[bi + 1, bj - 1][0][-1:], diagonal=False)
    n = acc.n
    tot, hu = np.concatenate(acc.tot), np.concatenate(acc.hu)
    if pairs:
        p = np.array(pairs) - 1
        graph = coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), shape=(n, n))
        _, comp = connected_components(graph, directed=False)
    else:
        comp = np.arange(n)
    return np.bincount(comp, weights=tot), np.bincount(comp, weights=hu)


def _touch(*, a: np.ndarray, b: np.ndarray, diagonal: bool) -> list[tuple[int, int]]:
    shifts = [(a, b)] + ([(a[:-1], b[1:]), (a[1:], b[:-1])] if diagonal else [])
    out = []
    for x, y in shifts:
        m = (x > 0) & (y > 0)
        out += list(zip(x[m].tolist(), y[m].tolist(), strict=True))
    return out


def break_even(*, area_ha: np.ndarray, loss: str) -> np.ndarray:
    """Return each patch's break-even share of damaging years (inf where the strip eats the patch)."""
    k = np.clip(1 - BUFFER_M / np.sqrt(area_ha * 10_000), 0, None) * (1 - REFUGE["central"])
    with np.errstate(divide="ignore"):
        return np.where(k > 0, S / (gain(loss=loss) * k), np.inf)


def _wmedian(*, v: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, c[-1] / 2)])


def main() -> None:
    """Print each year's control, patch-size distribution and the share of maize area that could pay."""
    geoms, stat = border(), eurostat_area()
    verdict_shares: dict[int, float] = {}
    lines = []
    for year, url in MAPS.items():
        res = label_year(url=url, geoms=geoms)
        mapped = res[4][1].sum() * PX_HA
        off = mapped / stat[year] - 1
        lines.append(f"{year}: mapped maize {mapped:,.0f} ha, Eurostat {stat[year]:,.0f} ha, off {off:+.1%}")
        if abs(off) > VOID_OFF:
            lines.append(f"  void: off by more than {VOID_OFF:.0%}")
            continue
        for c, (tot, hu) in res.items():
            keep = hu > 0
            area, w = tot[keep] * PX_HA, hu[keep]
            tag = "decides" if c == 4 else "sensitivity"
            lines.append(
                f"  {c}-connected ({tag}): {int(keep.sum())} patches; area-weighted median patch "
                f"{_wmedian(v=area, w=w):,.1f} ha; share of maize area in patches >= 20/50/100 ha: "
                + "/".join(f"{w[area >= t].sum() / w.sum():.3f}" for t in (20, 50, 100))
            )
            for loss in SHARES:
                fstar = break_even(area_ha=area, loss=loss)
                shares = [w[fstar <= x].sum() / w.sum() for x in SHOWN]
                if c == 4 and loss == "central":
                    verdict_shares[year] = shares[0]
                lines.append(
                    f"    {loss} loss: area-weighted median f* {_wmedian(v=fstar, w=w):.3f}; share with f* <= "
                    + ", ".join(f"{x}: {s:.3f}" for x, s in zip(SHOWN, shares, strict=True))
                )
        print("\n".join(lines[-12:]), flush=True)
    if len(verdict_shares) < len(MAPS):
        verdict = "void (a year failed the Eurostat control)"
    elif all(s < 0.5 for s in verdict_shares.values()):
        verdict = "most maize area cannot pay"
    elif all(s >= 0.5 for s in verdict_shares.values()):
        verdict = "most maize area could pay in some years"
    else:
        verdict = "mixed"
    lines.append(f"verdict (f* <= 1 share, central loss, 4-connected): {verdict}")
    Path("out").mkdir(exist_ok=True)
    Path("out/maize_layout.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(lines[-1])


if __name__ == "__main__":
    main()
