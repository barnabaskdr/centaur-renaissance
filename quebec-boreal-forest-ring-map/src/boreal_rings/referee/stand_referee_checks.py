"""Referee checks on stand results: the dome (center minus 1.4-1.8 radii, from trough.csv's radial profiles) of rings
against controls on the same ecoforest stand type, and the stand-boundary AUC with a bootstrap over 10 km cells.
Run from the probe folder: uv run python -m boreal_rings.referee.stand_referee_checks"""

import csv
import statistics as st

import numpy as np

RES = "results"
SEED, BOOT, CELL_DEG = 20261130, 2000, 0.1  # 0.1 deg is about 10 km


def _dome(r: dict) -> float | None:
    c = [float(r[f"b{x / 100:.2f}"]) for x in range(0, 25, 5) if r[f"b{x / 100:.2f}"]]
    o = [float(r[f"b{x / 100:.2f}"]) for x in range(140, 185, 5) if r[f"b{x / 100:.2f}"]]
    return (st.median(c) - st.median(o)) * 100 if c and o else None


def _key(r: dict) -> tuple:
    return r["kind"] == "ring", round(float(r["lat"]), 4), round(float(r["lon"]), 4)


def _auc(x: np.ndarray, *, y: np.ndarray) -> float:
    return float((x[:, None] > y[None, :]).mean() + 0.5 * (x[:, None] == y[None, :]).mean())


def main() -> None:
    """Print the dome per stand type and the bootstrapped stand-boundary AUC."""
    eco = {_key(r): r for r in csv.DictReader(open(f"{RES}/ecoforest.csv"))}
    stands = {
        "black spruce": lambda a: (a["GR_ESS"] or "").startswith("EN"),
        "non-forest": lambda a: bool(a["CO_TER"]),
        "other forest": lambda a: not (a["GR_ESS"] or "").startswith("EN") and not a["CO_TER"],
    }
    prof = list(csv.DictReader(open(f"{RES}/trough.csv")))
    for name, f in stands.items():
        rd, cd = [], []
        for r in prof:
            a, d = eco.get(_key(r)), _dome(r)
            if a is not None and d is not None and f(a):
                (rd if r["kind"] == "ring" else cd).append(d)
        q = float(np.percentile(cd, 95))
        print(f"dome {name}: rings {len(rd)} median {st.median(rd):.0f} cm, controls {len(cd)} median "
              f"{st.median(cd):.0f} cm, rings above controls' 95th pct {np.mean(np.array(rd) > q):.2f}")  # fmt: skip
    rows = [r for r in eco.values() if r["follow"]]
    ring_cell = {
        r["ring"]: (round(float(r["lat"]) / CELL_DEG), round(float(r["lon"]) / CELL_DEG))
        for r in rows
        if r["kind"] == "ring"
    }
    by: dict[tuple, list] = {}
    for r in rows:
        if r["ring"] in ring_cell:
            by.setdefault(ring_cell[r["ring"]], []).append((r["kind"] == "ring", float(r["follow"])))
    cells = list(by)

    def auc_of(rs: list) -> float:
        x = np.array([v for k, v in rs if k])
        y = np.array([v for k, v in rs if not k])
        return _auc(x, y=y)

    obs = auc_of([v for c in cells for v in by[c]])
    rng = np.random.default_rng(SEED)
    boot = [auc_of([v for i in rng.integers(len(cells), size=len(cells)) for v in by[cells[i]]]) for _ in range(BOOT)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"boundary AUC {obs:.2f} (95% over {len(cells)} 10 km cells {lo:.2f}-{hi:.2f}), "
          f"share of resamples at or below 0.5 {np.mean(np.array(boot) <= 0.5):.4f}")  # fmt: skip


if __name__ == "__main__":
    main()
