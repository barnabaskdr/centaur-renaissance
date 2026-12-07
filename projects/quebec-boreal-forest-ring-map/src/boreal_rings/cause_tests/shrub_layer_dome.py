"""Is the dome the shrub layer classed as ground? Per circle of data/trough.csv, HRDEM's surface-minus-terrain height
gives the shrub share (0.5-2 m) and median vegetation height inside 0.5 R and over 1.4-1.8 R; the controls' domes are
regressed on the centre-minus-outside contrasts and the rings' residual domes tested. Rule and line: docs/cause.md's
shrub-layer freeze of 2026-12-07. Run from the data folder: uv run python -m boreal_rings.cause_tests.shrub_layer_dome"""

import csv
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from rasterio.windows import from_bounds
from scipy.stats import mannwhitneyu

from boreal_rings.cause_tests import annular_trough_profiles as trough

P_MAX, SHARE = 0.01, 0.5
LOW, HIGH = 0.5, 2.0  # shrub layer, metres of surface over terrain
OUT = "results/shrub-layer.csv"


# DTM and DSM hrefs with the DTM's bounds, in annular_trough_profiles.py's project order.
def _items() -> list[tuple[str, str, object]]:
    fs = json.load(open("data/hrdem-stac.json"))["features"]
    dsm = {f["assets"]["dtm"]["href"]: f["assets"]["dsm"]["href"] for f in fs}
    return [(u, dsm[u], b) for u, b in trough._items()]


def _shrub(h: np.ndarray) -> float:
    v = h[np.isfinite(h)]
    return float(np.mean((v >= LOW) & (v < HIGH))) if v.size else float("nan")


# Dome and centre/outside vegetation from the first project with under 10% nodata inside 1.8 R, as the trough rule.
def _measure(c: dict, *, items: list) -> dict | None:
    x, y = trough.TO.transform(c["lon"], c["lat"])
    r = c["d"] / 2
    for u, s, b in items:
        if not (b.left < x - 2 * r and x + 2 * r < b.right and b.bottom < y - 2 * r and y + 2 * r < b.top):
            continue
        ds = trough._open(u)
        w = from_bounds(x - 2 * r, y - 2 * r, x + 2 * r, y + 2 * r, ds.transform).round_offsets().round_lengths()
        z = ds.read(1, window=w, masked=True).astype(float).filled(np.nan)
        yy, xx = np.mgrid[0 : z.shape[0], 0 : z.shape[1]]
        px, py = ds.window_transform(w) * (xx + 0.5, yy + 0.5)
        rr = np.hypot(px - x, py - y) / r
        if np.isnan(z[rr < 1.8]).mean() > trough.MAX_NODATA:
            continue
        dsm = trough._open(s)
        h = dsm.read(1, window=from_bounds(*ds.window_bounds(w), dsm.transform).round_offsets().round_lengths(),
                     out_shape=z.shape, masked=True).astype(float).filled(np.nan) - z  # fmt: skip
        inn, out = rr < 0.5, (rr >= 1.4) & (rr < 1.8)
        return {"dome": float(np.nanmedian(z[inn]) - np.nanmedian(z[out])), "d_shrub": _shrub(h[inn]) - _shrub(h[out]),
                "d_height": float(np.nanmedian(h[inn]) - np.nanmedian(h[out]))}  # fmt: skip
    return None


def main() -> None:
    """Measure every circle of data/trough.csv, write OUT and print the test against the frozen line."""
    circles = list(csv.DictReader(open("data/trough.csv")))
    for c in circles:
        c["lat"], c["lon"], c["d"] = float(c["lat"]), float(c["lon"]), float(c["d"])
    items = _items()
    with ThreadPoolExecutor(16) as ex:
        ms = list(ex.map(lambda c: _measure(c, items=items), circles))
    rows = [{"kind": c["kind"], "ring": c["ring"], **m} for c, m in zip(circles, ms, strict=True) if m is not None]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["kind", "ring", "dome", "d_shrub", "d_height"])
        w.writeheader()
        w.writerows(rows)
    rows = [r for r in rows if all(np.isfinite([r["dome"], r["d_shrub"], r["d_height"]]))]
    X = {k: np.array([[1.0, r["d_shrub"], r["d_height"]] for r in rows if r["kind"] == k]) for k in ("ring", "control")}
    y = {k: np.array([r["dome"] for r in rows if r["kind"] == k]) for k in ("ring", "control")}
    beta = np.linalg.lstsq(X["control"], y["control"], rcond=None)[0]
    res = {k: y[k] - X[k] @ beta for k in y}
    p = float(mannwhitneyu(res["ring"], res["control"], alternative="greater").pvalue)
    raw, left = float(np.median(y["ring"])), float(np.median(res["ring"]))
    print(f"rings {len(y['ring'])}, controls {len(y['control'])}; control fit dome = {beta[0] * 100:+.1f} cm "
          f"{beta[1] * 100:+.1f} cm per unit shrub contrast {beta[2] * 100:+.1f} cm per m height contrast")  # fmt: skip
    for k in y:
        print(
            f"{k}: median shrub contrast {np.median(X[k][:, 1]):+.3f}, height contrast {np.median(X[k][:, 2]):+.2f} m"
        )
    print(
        f"ring dome median {raw * 100:+.1f} cm, residual {left * 100:+.1f} cm; residual vs controls one-sided P {p:.2g}"
    )
    if p < P_MAX and left >= SHARE * raw:
        print("verdict: not a shrub-layer artefact")
    elif left < SHARE * raw:
        print("verdict: shrub-layer artefact supported")
    else:
        print("verdict: inconclusive")
    m = (X["ring"][:, 1] <= 0) & (X["ring"][:, 2] >= 0)
    print(f"rings whose centre is no shrubbier and no lower than outside: {m.sum()}, median dome "
          f"{np.median(y['ring'][m]) * 100:+.1f} cm")  # fmt: skip


if __name__ == "__main__":
    main()
