"""Post-hoc checks the 2026-11-29 cold read of note.md asked for; none was preregistered. Each reuses the Hungarian
ranking's ring, background and flag line. matched: listed vs density-matched unlisted OSM buildings, writing
out/curves_KEY.csv; inject: recall of a sinking cell; known: Groningen's gas-field bowl; series: the Ellerby
cluster's time series; coal: regional cluster controls. Arguments: matched|inject|known|series|coal hu|nl|en"""

import csv
import io
import json
import math
import random
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from httpx import Client

from heritage_subsidence.coal_area_test import LAYERS, fisher_greater, inside
from heritage_subsidence.hungary_cells import CELL_M, laea
from heritage_subsidence.hungary_relative_ranking import FLAG_PCT, NULL_CELLS, OUTER_M, SEED, relative

OUT = Path("out")
COUNTRY = {
    "hu": ("dl", "out/hungary_monuments_relative.csv", "hungary"),
    "nl": ("dl_nl", "out/netherlands_monuments_relative.csv", "netherlands"),
    "en": ("dl_en", "out/england_monuments_relative.csv", "england"),
}
UNLISTED_N, NEAR_LISTED_M, DENSITY_R = 100_000, 30.0, 5  # density: buildings in the 11 x 11 cells around a building
INJECT_MM = (2, 4, 6, 8, 10, 15)
BOOT = 2000
GRONINGEN, GRONINGEN_KM = (53.33, 6.75), 15.0  # about the centre of the gas field's subsidence bowl near Loppersum
ELLERBY, CLUSTER_M, CONTROL_KM, CONTROL_N = (54.5209, -0.7656), 1000.0, 30.0, 10


def _zips(key: str, *, comp: str) -> list[Path]:
    return sorted(Path(COUNTRY[key][0]).glob(f"EGMS_L3_*_100km_{comp}_2020_2025_1.zip"))


def _near(key: str, *, comp: str, x: float, y: float, radius_m: float) -> pd.DataFrame:
    parts = []
    for z in _zips(key=key, comp=comp):
        with zipfile.ZipFile(z) as zf, zf.open(z.with_suffix(".csv").name) as f:
            for ch in pd.read_csv(f, chunksize=200_000):
                parts.append(ch[np.hypot(ch["easting"] - x, ch["northing"] - y) <= radius_m])
    c = pd.concat(parts, ignore_index=True)
    c["ex"], c["ny"] = c["easting"].round().astype(int), c["northing"].round().astype(int)
    return c.drop_duplicates(["ex", "ny"])


class Grid:
    """One country's vertical Ortho grid, with its frozen background and flag line."""

    def __init__(self, key: str, *, comp: str = "U") -> None:
        _, reg, _ = COUNTRY[key]
        parts = []
        for z in _zips(key=key, comp=comp):
            with zipfile.ZipFile(z) as zf, zf.open(z.with_suffix(".csv").name) as f:
                rows = csv.DictReader(io.TextIOWrapper(f))
                cols = ("easting", "northing", "mean_velocity")
                parts.append(pd.DataFrame([[float(r[k] or "nan") for k in cols] for r in rows], columns=pd.Index(cols)))
        c = pd.concat(parts, ignore_index=True)
        c["ex"], c["ny"] = c["easting"].round().astype(int), c["northing"].round().astype(int)
        self.cells = c.drop_duplicates(["ex", "ny"])
        xs, ys = self.cells["ex"].to_numpy(), self.cells["ny"].to_numpy()
        self.x0, self.y1 = xs.min(), ys.max()
        self.grid = np.full(((self.y1 - ys.min()) // CELL_M + 1, (xs.max() - self.x0) // CELL_M + 1), np.nan)
        self.grid[(self.y1 - ys) // CELL_M, (xs - self.x0) // CELL_M] = self.cells["mean_velocity"].to_numpy()
        m = pd.read_csv(reg)
        m = m[m["x"].notna()].copy()
        m["row"], m["col"] = self.rc(x=m["x"].to_numpy(), y=m["y"].to_numpy())
        ok = (m["row"] >= 0) & (m["row"] < self.grid.shape[0]) & (m["col"] >= 0) & (m["col"] < self.grid.shape[1])
        self.listed = m[ok].copy()
        self.listed["rel2"] = relative(grid=self.grid, rows=self.listed["row"].to_numpy(),
                                       cols=self.listed["col"].to_numpy())  # fmt: skip
        rng = np.random.default_rng(SEED)
        near = np.zeros_like(self.grid, dtype=bool)
        r = OUTER_M // CELL_M
        for y, x in zip(self.listed["row"], self.listed["col"], strict=True):
            near[max(y - r, 0) : y + r + 1, max(x - r, 0) : x + r + 1] = True
        ny, nx = np.nonzero(near & np.isfinite(self.grid))
        pick = rng.choice(len(ny), size=NULL_CELLS, replace=False)
        null = relative(grid=self.grid, rows=ny[pick], cols=nx[pick])
        self.null = null[np.isfinite(null)]
        self.line = float(np.percentile(self.null, FLAG_PCT))

    def rc(self, x: np.ndarray, *, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the grid row and column of the cells holding each point."""
        cx, cy = (x // CELL_M) * CELL_M + CELL_M // 2, (y // CELL_M) * CELL_M + CELL_M // 2
        return ((self.y1 - cy) // CELL_M).astype(int), ((cx - self.x0) // CELL_M).astype(int)


def _clusters(x: np.ndarray, *, y: np.ndarray) -> list[list[int]]:
    lab = list(range(len(x)))

    def find(i: int) -> int:
        while lab[i] != i:
            i = lab[i]
        return i

    for i in range(len(x)):
        for j in range(i):
            if math.hypot(x[i] - x[j], y[i] - y[j]) <= CLUSTER_M:
                lab[find(i)] = find(j)
    out: dict[int, list[int]] = {}
    for i in range(len(x)):
        out.setdefault(find(i), []).append(i)
    return list(out.values())


def matched(key: str) -> None:
    """Print flag rates of listed and of density-matched unlisted buildings, by building, cell and cluster."""
    g = Grid(key)
    lst = g.listed[g.listed["rel2"].notna()]
    flag = lst["rel2"] < g.line
    cl = _clusters(lst.loc[flag, "x"].to_numpy(), y=lst.loc[flag, "y"].to_numpy())
    cells = set(zip(lst.loc[flag, "row"], lst.loc[flag, "col"], strict=True))
    print(f"{key}: flag line {g.line:.2f} mm/yr; listed {len(lst)}, flagged {flag.sum()} in {len(cells)} cells and "
          f"{len(cl)} clusters within {CLUSTER_M:.0f} m")  # fmt: skip
    lo, hi = np.percentile([np.percentile(np.random.default_rng(SEED + i).choice(g.null, len(g.null)), FLAG_PCT)
                            for i in range(BOOT)], [2.5, 97.5])  # fmt: skip
    print(f"flag line 95% bootstrap interval {lo:.2f} to {hi:.2f} mm/yr")
    bx, by = np.load(Path("data") / f"{COUNTRY[key][2]}_buildings.npy").astype(float)
    br, bc = g.rc(x=bx, y=by)
    ok = (br >= 0) & (br < g.grid.shape[0]) & (bc >= 0) & (bc < g.grid.shape[1])
    bx, by, br, bc = bx[ok], by[ok], br[ok], bc[ok]
    count = np.zeros_like(g.grid)
    np.add.at(count, (br, bc), 1)
    win = 2 * DENSITY_R + 1
    cs = np.pad(count, ((DENSITY_R + 1, DENSITY_R), (DENSITY_R + 1, DENSITY_R))).cumsum(0).cumsum(1)
    dens = cs[win:, win:] - cs[:-win, win:] - cs[win:, :-win] + cs[:-win, :-win]
    listed_cells = set(zip(g.listed["row"], g.listed["col"], strict=True))
    rng = np.random.default_rng(SEED)
    cand = rng.permutation(len(bx))
    keep = []
    lx, ly = g.listed["x"].to_numpy(), g.listed["y"].to_numpy()
    order = np.argsort(lx)
    for i in cand:
        if (br[i], bc[i]) in listed_cells:
            a, b = np.searchsorted(lx[order], [bx[i] - NEAR_LISTED_M, bx[i] + NEAR_LISTED_M])
            near = order[a:b]
            if len(near) and np.min(np.hypot(lx[near] - bx[i], ly[near] - by[i])) <= NEAR_LISTED_M:
                continue
        keep.append(i)
        if len(keep) == UNLISTED_N:
            break
    k = np.array(keep)
    rel = relative(grid=g.grid, rows=br[k], cols=bc[k])
    has = np.isfinite(rel)
    ud, ld = dens[br[k][has], bc[k][has]], dens[lst["row"].to_numpy(), lst["col"].to_numpy()]
    edges = np.unique(np.percentile(ld, np.linspace(0, 100, 11)))
    ub, lb = np.clip(np.digitize(ud, edges[1:-1]), 0, len(edges) - 2), np.digitize(ld, edges[1:-1])
    w = np.zeros(len(ud))
    for b in range(len(edges) - 1):
        n_u = (ub == b).sum()
        if n_u:
            w[ub == b] = (lb == b).mean() / n_u
    uf = rel[has] < g.line
    ucells = len(set(zip(br[k][has][uf], bc[k][has][uf], strict=True)))
    print(f"OSM buildings in the grid {len(bx)}; unlisted sampled {len(k)}, with a relative velocity {has.sum()}")
    print(f"listed flag rate {flag.mean():.4f}; unlisted raw {uf.mean():.4f}, density-matched {np.sum(w * uf):.4f}; "
          f"background cells {FLAG_PCT / 100:.4f}")  # fmt: skip
    print(f"unlisted flagged {uf.sum()} in {ucells} cells")
    print(f"listed median relative {lst['rel2'].median():+.2f}, unlisted median {np.median(rel[has]):+.2f} mm/yr")
    ur, ratios = rel[has], []
    lx_all, ly_all, lrel = lst["x"].to_numpy(), lst["y"].to_numpy(), lst["rel2"].to_numpy()
    print(f"unlisted with a velocity {len(ur)}, flagged {uf.sum()}, effective size after weighting "
          f"{w.sum() ** 2 / np.sum(w**2):.0f}")  # fmt: skip
    for i in range(BOOT):
        r = np.random.default_rng(SEED + i)
        line = float(np.percentile(r.choice(g.null, len(g.null)), FLAG_PCT))
        fl = lrel < line
        sizes = np.array([len(c) for c in _clusters(lx_all[fl], y=ly_all[fl])]) if fl.any() else np.array([1])
        n_cl = r.poisson(r.gamma(fl.any() * len(sizes) + 0.5))
        n_fl = r.choice(sizes, n_cl).sum() if n_cl else 0
        j = r.integers(0, len(ur), len(ur))
        um = np.sum(w[j] * (ur[j] < line)) / np.sum(w[j])
        ratios.append(n_fl / len(lst) / um if um > 0 else np.nan)
    rlo, rhi = np.nanpercentile(ratios, [2.5, 97.5])
    print(f"listed over density-matched unlisted rate {flag.mean() / np.sum(w * uf):.2f}, 95% interval {rlo:.2f} to "
          f"{rhi:.2f} (line resampled, flag clusters Jeffreys-Poisson, unlisted buildings resampled)")  # fmt: skip
    for pct in (0.25, 1.0):
        line = float(np.percentile(g.null, pct))
        print(f"line at {pct} percentile {line:.2f} mm/yr: listed {(lrel < line).mean():.5f}, "
              f"unlisted density-matched {np.sum(w * (ur < line)):.5f}")  # fmt: skip
    with open(Path("out") / f"curves_{key}.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["kind", "rel", "weight"])
        out.writerows(("unlisted", f"{r:.2f}", f"{wt:.3g}") for r, wt in zip(rel[has], w, strict=True))
        out.writerows(("background", f"{r:.2f}", "1") for r in g.null)


def inject(key: str) -> None:
    """Print the share of listed buildings flagged once their cell sinks X mm/yr faster; the ring is unchanged."""
    g = Grid(key)
    rel = g.listed["rel2"].dropna().to_numpy()
    print(f"{key}: flag line {g.line:.2f} mm/yr, {len(rel)} listed buildings")
    for x in INJECT_MM:
        print(f"  cell {x} mm/yr faster: recall {(rel - x < g.line).mean():.3f}")


def known(key: str) -> None:
    """Print listed buildings over Groningen's gas-field bowl: absolute and relative velocity, and flags."""
    g = Grid(key)
    gx, gy = laea(np.array([GRONINGEN[0]]), lon=np.array([GRONINGEN[1]]))
    d = np.hypot(g.listed["x"] - gx[0], g.listed["y"] - gy[0]) / 1000
    sel = g.listed[(d <= GRONINGEN_KM) & g.listed["rel2"].notna()]
    u = g.grid[sel["row"], sel["col"]]
    print(f"{key}: {len(sel)} listed buildings within {GRONINGEN_KM:.0f} km of the bowl centre; median absolute "
          f"{np.nanmedian(u):+.2f} mm/yr, median relative {sel['rel2'].median():+.2f}; flagged "
          f"{(sel['rel2'] < g.line).sum()}")  # fmt: skip


def series(key: str) -> None:
    """Print the Ellerby cluster's yearly displacement against its ring, vertical and east-west."""
    ex, ey = laea(np.array([ELLERBY[0]]), lon=np.array([ELLERBY[1]]))
    for comp in ("U", "E"):
        cells = _near(key=key, comp=comp, x=float(ex[0]), y=float(ey[0]), radius_m=3000)
        dates = [c for c in cells.columns if c[:2] == "20" and c[:8].isdigit()]
        d = np.hypot(cells["ex"] - ex[0], cells["ny"] - ey[0])
        core, ring = cells[d <= 300], cells[(d >= 1000) & (d <= 3000)]
        mc, mr = core["mean_velocity"].mean(), ring["mean_velocity"].median()
        print(f"{comp}: {len(core)} cells within 300 m, {len(ring)} in the ring; mean velocity core {mc:+.1f}, "
              f"ring median {mr:+.1f} mm/yr")  # fmt: skip
        yrs = sorted({c[:4] for c in dates})
        for y in yrs:
            cols = [c for c in dates if c[:4] == y]
            print(f"  {y}: core {core[cols].to_numpy().mean():+.1f} mm, ring {np.median(ring[cols].to_numpy()):+.1f}")


def coal(key: str) -> None:
    """Print the share of flagged clusters in the coal reporting area against listed controls within CONTROL_KM."""
    with open(COUNTRY[key][1]) as fh:
        rows = [r for r in csv.DictReader(fh) if r["rel"]]
    flagged = [r for r in rows if float(r["rel"]) < -6.30]
    rest = [r for r in rows if float(r["rel"]) >= -6.30]
    fx = np.array([float(r["x"]) for r in flagged])
    fy = np.array([float(r["y"]) for r in flagged])
    rx, ry = np.array([float(r["x"]) for r in rest]), np.array([float(r["y"]) for r in rest])
    cache_path = OUT / "out" / "mining_check_points.json"
    cache = json.loads(cache_path.read_text())
    rng = random.Random(SEED)
    cl_in = ctl_in = ctl_n = 0
    cls = _clusters(fx, y=fy)
    with Client() as client:

        def hit(r: dict) -> bool:
            for layer in LAYERS:
                k = f"{r['id']}|{layer}"
                if k not in cache:
                    cache[k] = inside(client=client, layer=layer, lat=float(r["lat"]), lon=float(r["lon"]))
                    time.sleep(0.2)
            return any(cache[f"{r['id']}|{layer}"] for layer in LAYERS)

        for c in cls:
            cl_in += any(hit(flagged[i]) for i in c)
            cx, cy = fx[c].mean(), fy[c].mean()
            near = np.nonzero(np.hypot(rx - cx, ry - cy) <= CONTROL_KM * 1000)[0].tolist()
            for i in rng.sample(near, min(CONTROL_N, len(near))):
                ctl_in += hit(rest[i])
                ctl_n += 1
    cache_path.write_text(json.dumps(cache))
    p = fisher_greater(cl_in, b=len(cls) - cl_in, c=ctl_in, d=ctl_n - ctl_in)
    print(f"{key}: {len(cls)} flagged clusters, {cl_in} in the reporting area; regional controls {ctl_in}/{ctl_n}; "
          f"one-sided Fisher p {p:.4f}")  # fmt: skip


if __name__ == "__main__":
    {"matched": matched, "inject": inject, "known": known, "series": series, "coal": coal}[sys.argv[1]](sys.argv[2])
