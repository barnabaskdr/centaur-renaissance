"""Run the post-hoc checks the 2026-11-29 cold read of note.md asked for; none was preregistered.

stands: stand-map shares with view-bootstrap intervals; dome: rings' dome beyond the controls'; moran: clustering on
literature-dot and random views only; harvest: the covariate fit with harvested share; profile: HRDEM, online."""

import csv
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import shapely
from rasterio.windows import from_bounds
from sklearn.linear_model import PoissonRegressor

import boreal_rings.cause_tests.view_covariates as cv
from boreal_rings.cause_tests import annular_trough_profiles as trough
from boreal_rings.cause_tests import ecoforest_stands as eco
from boreal_rings.cause_tests.ring_rich_view_geology import _moran
from boreal_rings.ring_set.ring_control_circles import controls, rings

SEED, DRAWS = 20261129, 2000
HARVEST = ("CPR", "CT", "CHT", "CPT", "CPRS_U", "PRR", "PLR", "P")  # cut, partial-cut and plantation origins
GRID = 11  # points a side sampled across each 2.5 km view for its harvested share
FAR = 4.0  # profile radius, in ring radii
PLANE = (2.0, 4.0)  # annulus, in radii, whose least-squares plane is taken out of each profile
STANDS = {
    "black spruce group": lambda a: a["GR_ESS"].startswith("EN"),
    "non-forest land": lambda a: bool(a["CO_TER"]),
    "120-year age class": lambda a: a["CL_AGE"] == "120",
    "organic deposit": lambda a: a["DEP_SUR"].startswith("7"),
}


def stands() -> None:
    """Print ring and control shares with 95% intervals on their difference, resampling labelling views."""
    rows = list(csv.DictReader(open(eco.OUT)))
    view = {r["ring"]: r["view"] for r in rows if r["kind"] == "ring"}
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(view.get(r["ring"], "?"), []).append(r)
    names, rng = sorted(groups), np.random.default_rng(SEED)
    print(f"{len(names)} labelling views")
    for name, f in STANDS.items():
        diffs = []
        for _ in range(DRAWS):
            take = [r for g in rng.choice(names, len(names)) for r in groups[g]]
            ring = [f(r) for r in take if r["kind"] == "ring"]
            ctrl = [f(r) for r in take if r["kind"] == "control"]
            diffs.append(np.mean(ring) - np.mean(ctrl))
        ring = np.mean([f(r) for r in rows if r["kind"] == "ring"])
        ctrl = np.mean([f(r) for r in rows if r["kind"] == "control"])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        print(
            f"{name}: rings {ring:.2f}, controls {ctrl:.2f}, difference {ring - ctrl:+.2f} (95% {lo:+.2f} to {hi:+.2f})"
        )


def dome() -> None:
    """Print each ring's centre-minus-outside height against the controls' 95th percentile, and by diameter."""
    rows = list(csv.DictReader(open(trough.OUT)))
    h = {
        k: np.array([float(r["b0.00"]) - float(r["b1.95"]) for r in rows if r["kind"] == k])
        for k in ("ring", "control")
    }
    d = np.array([float(r["d"]) for r in rows if r["kind"] == "ring"])
    cut = np.nanpercentile(h["control"], 95)
    above = np.nanmean(h["ring"] > cut)
    print(f"controls' 95th percentile {cut * 100:.1f} cm; rings above it {above:.2f} of {len(h['ring'])}")
    print(f"rings exceeding it beyond the 5% controls do: at least {(above - 0.05) / 0.95:.2f} of rings")
    for lo, hi in ((0, 150), (150, 300), (300, 10_000)):
        m = (d >= lo) & (d < hi)
        print(f"diameter {lo}-{hi} m: {m.sum()} rings, median dome {np.nanmedian(h['ring'][m]) * 100:.0f} cm")


def moran() -> None:
    """Run ring_rich_view_geology.py's residual Moran's I on literature-dot and random views only."""
    rows = [r for r in csv.DictReader(open("data/rich.csv")) if r["type"] != "dense"]
    counts = Counter(r["deposit"] for r in rows)
    ref = counts.most_common(1)[0][0]
    deps = sorted(g for g, n in counts.items() if g != ref and n >= 10)
    rows = [r for r in rows if r["deposit"] == ref or r["deposit"] in deps]
    x, _ = cv._design(rows, deps=deps)
    y = np.array([float(r["rings"]) for r in rows])
    mu = PoissonRegressor(alpha=0, max_iter=1000).fit(x, y).predict(x)
    z = (y - mu) / np.sqrt(mu)
    z -= z.mean()
    xy = np.array([cv._km(float(r["lon"]), lat=float(r["lat"])) for r in rows])
    dist = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    rng = np.random.default_rng(20261123)
    perms = [rng.permutation(len(z)) for _ in range(9999)]
    print(f"{len(rows)} views, {int(y.sum())} rings")
    for lo, hi in ((0, 3), (3, 6), (6, 12), (12, 25)):
        w = ((dist > lo) & (dist <= hi)).astype(float)
        np.fill_diagonal(w, 0)
        i = _moran(z, w=w)
        p = (1 + sum(_moran(z[q], w=w) >= i for q in perms)) / 10_000
        print(f"  {lo}-{hi} km: I {i:.3f}, one-sided p {p:.4f}")


def harvest() -> None:
    """Refit view_covariates.py's primary model with each view's share of stands of cut or plantation origin."""
    rows = list(csv.DictReader(cv.TABLE.open()))
    eco.BBOX = (-80.5, 48.7, -76.9, 50.6)
    polys, attrs = eco._stands()
    tree = shapely.STRtree(polys)
    keep = []
    for r in rows:
        x0, y0 = eco.TO.transform(float(r["lon"]), float(r["lat"]))
        g = np.linspace(-1250, 1250, GRID)
        pts = shapely.points([x0 + a for a in g for _ in g], [y0 + b for _ in g for b in g])
        hit = tree.query(pts, predicate="within")
        if len(set(hit[0].tolist())) < 0.5 * len(pts):
            continue  # under half the view on the stand map
        origin = [attrs[int(j)]["ORIGINE"] for j in hit[1]]
        keep.append(dict(r, harvest=sum(o in HARVEST for o in origin) / len(origin)))
    clay = [r for r in keep if r["deposit"] == "glaciolacustrine"]
    peat = [r for r in keep if r["deposit"] == "organic"]
    share = {name: np.mean([r["harvest"] for r in group]) for name, group in (("clay", clay), ("organic", peat))}
    print(f"views on the stand map {len(keep)} of {len(rows)}; mean harvested share: clay views "
          f"{share['clay']:.2f} ({len(clay)}), organic {share['organic']:.2f}")  # fmt: skip
    cv._fit(keep, "primary, same views, no harvest term")
    cv.TERMS = [*cv.TERMS, "harvest"]
    cv._fit(keep, "primary with harvested share")


def _profile(c: dict, *, urls: list) -> np.ndarray | None:
    x, y = trough.TO.transform(c["lon"], c["lat"])
    r, span = c["d"] / 2, FAR * c["d"] / 2
    for u, b in urls:
        if not (b.left < x - span and x + span < b.right and b.bottom < y - span and y + span < b.top):
            continue
        ds = trough._open(u)
        w = from_bounds(x - span, y - span, x + span, y + span, ds.transform).round_offsets().round_lengths()
        z = ds.read(1, window=w, masked=True).astype(float).filled(np.nan)
        t = ds.window_transform(w)
        yy, xx = np.mgrid[0 : z.shape[0], 0 : z.shape[1]]
        px, py = t * (xx + 0.5, yy + 0.5)
        rr = np.hypot(px - x, py - y) / r
        ann = (rr >= PLANE[0]) & (rr < PLANE[1]) & np.isfinite(z)
        if np.isnan(z[rr < FAR]).mean() > trough.MAX_NODATA or ann.sum() < 100:
            continue
        a = np.column_stack([np.ones(ann.sum()), (px[ann] - x) / r, (py[ann] - y) / r])
        coef = np.linalg.lstsq(a, z[ann], rcond=None)[0]
        res = z - (coef[0] + coef[1] * (px - x) / r + coef[2] * (py - y) / r)
        k = (rr // 0.1).astype(int)
        return np.array([np.nanmean(res[k == i]) if np.any(k == i) else np.nan for i in range(int(FAR * 10))])
    return None


def profile() -> None:
    """Profile every ring and one control per ring to 4 radii, plane-detrended, and print medians with intervals."""
    rs = rings()
    cs = [c for i, c in enumerate(controls(rs)) if i % 10 == 0]
    urls = trough._items()
    circles = [dict(r, kind="ring") for r in rs] + [dict(c, kind="control") for c in cs]
    with ThreadPoolExecutor(16) as ex:
        profs = list(ex.map(lambda c: _profile(c, urls=urls), circles))
    rng = np.random.default_rng(SEED)
    out = {}
    for kind in ("ring", "control"):
        p = np.array([q for c, q in zip(circles, profs, strict=True) if q is not None and c["kind"] == kind])
        boot = np.array([np.nanmedian(p[rng.integers(0, len(p), len(p))], axis=0) for _ in range(500)])
        out[kind] = (np.nanmedian(p, axis=0), *np.nanpercentile(boot, [2.5, 97.5], axis=0), len(p))
    names = ("med", "lo", "hi", "n")
    arrays = {f"{k}_{n}": np.asarray(v) for k, vals in out.items() for n, v in zip(names, vals, strict=True)}
    np.savez_compressed("results/referee_profile.npz", allow_pickle=False, **arrays)
    for kind, (med, lo, hi, n) in out.items():
        print(f"{kind}s {n}: " + ", ".join(
            f"{(i + 0.5) / 10:.2f} R {med[i] * 100:+.0f} ({lo[i] * 100:+.0f} to {hi[i] * 100:+.0f})"
            for i in (0, 2, 5, 9, 12, 15, 19, 24, 29, 34, 39)))  # fmt: skip


if __name__ == "__main__":
    {"stands": stands, "dome": dome, "moran": moran, "harvest": harvest, "profile": profile}[sys.argv[1]]()
