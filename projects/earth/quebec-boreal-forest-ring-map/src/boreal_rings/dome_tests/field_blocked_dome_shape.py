"""Does the dome survive counting ring fields, not rings, and is its shape a groundwater mound's? Fields link rings whose
centres lie within LINK_KM; a field bootstrap of results/shrub-layer.csv's domes and of data/trough.csv's profiles tests
both. Rule and line: docs/cause.md's field-blocked freeze of 2026-12-07. Run from the data folder:
uv run python -m boreal_rings.dome_tests.field_blocked_dome_shape"""

import csv

import numpy as np
from scipy.sparse.csgraph import connected_components

LINK_KM, ALT_KM = 6.0, 3.0  # field linkage: the 3-6 km Moran range of cluster.log; ALT_KM reported without a line
BOOT, SEED, Q = 10_000, 20261207, 95  # field resamples, seed, control percentile a ring dome must exceed
NULL_SHARE = 0.05  # share of rings above the controls' Q-th percentile if rings were controls
MIN_DROP = 0.10  # metres from centre to rim for a profile to count in the shape test
CENTRE, HALF, RIM = (0.00, 0.05), (0.45, 0.50), (0.95, 1.00)  # profile bins averaged, in units of R
OUT = "results/field-blocked.csv"


def _fields(lat: np.ndarray, *, lon: np.ndarray, km: float) -> np.ndarray:
    y, x = np.radians(lat), np.radians(lon)
    d = 6371 * np.hypot((x[:, None] - x[None]) * np.cos((y[:, None] + y[None]) / 2), y[:, None] - y[None])
    return connected_components(d <= km, directed=False)[1]


# Inner-half share of the centre-to-rim drop of a profile h sampled at radii r (units of R), read as the bins are.
def _share(r: np.ndarray, *, h: np.ndarray) -> float:
    at = [float(np.mean([h[(r >= b) & (r < b + 0.05)].mean() for b in v])) for v in (CENTRE, HALF, RIM)]
    return (at[0] - at[1]) / (at[0] - at[2])


def _models() -> dict[str, float]:
    r = np.arange(0, 1.05, 0.0005)
    hs = {
        "ellipse": np.sqrt(np.clip(1 - r**2, 0, None)),  # uniform-recharge mound on a flat base
        "parabola": 1 - r**2,  # uniform-recharge mound on a thick saturated base: constant curvature
        "cone": 1 - r,
        "plateau": np.where(r < 0.8, 1.0, 1.0 - (r - 0.8) / 0.2),  # flat top, break at 0.8 R
    }
    return {k: _share(r, h=h) for k, h in hs.items()}


def _col(row: dict, *, bins: tuple) -> float:
    return float(np.mean([float(row[f"b{b:.2f}"]) for b in bins]))


def _boot(groups: list[np.ndarray], *, stat, rng: np.random.Generator) -> np.ndarray:
    n = len(groups)
    return np.array([stat(rng.integers(0, n, n)) for _ in range(BOOT)])


def _dome_test(rings: dict, *, ctrl: dict, field: dict, label: str, line: bool) -> None:
    ids = sorted(rings)
    fs = sorted({field[i] for i in ids})
    rg = {f: np.array([rings[i] for i in ids if field[i] == f]) for f in fs}
    cg = {f: np.concatenate([ctrl[i] for i in ids if field[i] == f]) for f in fs}
    sizes = np.array([len(rg[f]) for f in fs])

    def stat(pick: np.ndarray) -> tuple[float, float]:
        r = np.concatenate([rg[fs[k]] for k in pick])
        c = np.concatenate([cg[fs[k]] for k in pick])
        return float(np.median(r) - np.median(c)), float(np.mean(r > np.percentile(c, Q)))

    est = stat(np.arange(len(fs)))
    b = _boot(fs, stat=stat, rng=np.random.default_rng(SEED))
    lo = np.percentile(b, 2.5, axis=0)
    hi = np.percentile(b, 97.5, axis=0)
    print(f"{label}: {len(fs)} fields over {len(ids)} rings; largest {sizes.max()} rings, "
          f"{np.sum(sizes == 1)} single-ring fields")  # fmt: skip
    print(
        f"  median dome rings minus controls {est[0] * 100:+.1f} cm, field 95% {lo[0] * 100:+.1f} to {hi[0] * 100:+.1f}"
    )
    print(f"  rings above controls' {Q}th percentile {est[1]:.3f}, field 95% {lo[1]:.3f} to {hi[1]:.3f}")
    if line:
        ok = lo[0] > 0 and lo[1] > NULL_SHARE
        print(f"  verdict: {'passes: the dome survives field blocking' if ok else 'fails: not significant by field'}")


def main() -> None:
    """Run the field-blocked dome test and the shape test against the frozen lines, and write OUT."""
    domes = list(csv.DictReader(open("results/shrub-layer.csv")))
    prof = list(csv.DictReader(open("data/trough.csv")))
    where = {r["ring"]: (float(r["lat"]), float(r["lon"])) for r in prof if r["kind"] == "ring"}
    rings = {d["ring"]: float(d["dome"]) for d in domes if d["kind"] == "ring" and np.isfinite(float(d["dome"]))}
    rings = {i: v for i, v in rings.items() if i in where}
    ctrl: dict[str, list[float]] = {i: [] for i in rings}
    for d in domes:
        if d["kind"] == "control" and d["ring"] in ctrl and np.isfinite(float(d["dome"])):
            ctrl[d["ring"]].append(float(d["dome"]))
    rings = {i: v for i, v in rings.items() if ctrl[i]}
    ctrl_a = {i: np.array(v) for i, v in ctrl.items() if i in rings}
    ids = sorted(rings)
    lat, lon = np.array([where[i][0] for i in ids]), np.array([where[i][1] for i in ids])
    field = {km: dict(zip(ids, _fields(lat, lon=lon, km=km), strict=True)) for km in (LINK_KM, ALT_KM)}
    _dome_test(rings, ctrl=ctrl_a, field=field[LINK_KM], label=f"dome, fields linked within {LINK_KM:g} km", line=True)
    _dome_test(
        rings, ctrl=ctrl_a, field=field[ALT_KM], label=f"dome, fields linked within {ALT_KM:g} km (no line)", line=False
    )

    m = _models()
    print("model inner-half shares: " + ", ".join(f"{k} {v:.3f}" for k, v in m.items()))
    rows = []
    for r in prof:
        c, h, e = _col(r, bins=CENTRE), _col(r, bins=HALF), _col(r, bins=RIM)
        if np.isfinite([c, h, e]).all() and c - e >= MIN_DROP:
            rows.append({"kind": r["kind"], "ring": r["ring"], "drop": c - e, "share": (c - h) / (c - e)})
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["kind", "ring", "drop", "share"])
        w.writeheader()
        w.writerows(rows)
    sh = [r for r in rows if r["kind"] == "ring" and r["ring"] in field[LINK_KM]]
    fs = sorted({field[LINK_KM][r["ring"]] for r in sh})
    g = {f: np.array([r["share"] for r in sh if field[LINK_KM][r["ring"]] == f]) for f in fs}
    b = _boot(
        fs, stat=lambda p: float(np.median(np.concatenate([g[fs[k]] for k in p]))), rng=np.random.default_rng(SEED)
    )
    est, lo, hi = float(np.median([r["share"] for r in sh])), *np.percentile(b, [2.5, 97.5])
    cs = np.array([float(r["share"]) for r in rows if r["kind"] == "control"])
    print(f"shape: {len(sh)} rings dropping >= {MIN_DROP * 100:.0f} cm centre to rim, in {len(fs)} fields; "
          f"median inner-half share {est:.3f}, field 95% {lo:.3f} to {hi:.3f}")  # fmt: skip
    print(f"  controls dropping as much (no line): {len(cs)}, median share {np.median(cs):.3f}")
    if hi < m["ellipse"]:
        print("  verdict: flatter than a groundwater mound: a flat top with a break near the rim")
    elif lo > m["parabola"]:
        print("  verdict: steeper than a groundwater mound: peaked toward a cone")
    else:
        print("  verdict: consistent with a groundwater mound")


if __name__ == "__main__":
    main()
