"""Post-hoc reach of the null in the opposite-sign pairs: the decayed reach grid injected into one period's
opposite-sign sample (2016H or 2016G alone) at three sizes under five fresh seeds, each injection rescanned in the
windows holding its mass, then scored by that period's frozen rule. Arguments: H|G [MASS…] (one JSONL row per cell
into out/os_reach/), or tally (found in k of 5 per cell, from every row written)."""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scipy.stats import norm

from muon_pair_anomaly.report.referee_checks import _kin_inject
from muon_pair_anomaly.search import cathode, run2016g_scan
from muon_pair_anomaly.search import displaced_scan as scan

OUT = Path("out/os_reach")
MASSES = (12, 18, 25, 35, 45)
DXY = ((5, 20), (20, 200))
SIZES = (150, 300, 600)
SEEDS = (101, 102, 103, 104, 105)  # added to scan.SEED; disjoint from the seeds any earlier injection used


def _global_z(z: float, *, trials: int) -> float:
    p = min(1.0, trials * norm.sf(z))
    return float(norm.isf(p)) if p < 0.5 else 0.0


def _run(period: str, masses: list[int]) -> None:
    m0, x0 = scan.load(True) if period == "H" else run2016g_scan._load(os_=True)
    mu, c = run2016g_scan._calibration()
    ws = scan.windows()
    trials = len(ws) * sum(f < 1 for f in cathode.FPRS)
    jobs = []
    for mass in masses:
        holding = [k for k, w in enumerate(ws) if w[1][0] < mass < w[1][1]]
        for dxy in DXY:
            for n in SIZES:
                for seed in SEEDS:
                    m, x, acc = _kin_inject(m0, x0, mass, dxy, n, scan.SEED + seed)
                    jobs += [((mass, dxy[0], n, seed, acc), (k, m, x)) for k in holding]
    best: dict[tuple, tuple[float, float]] = {}
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
        for i, (key, (_, _, _, rows)) in enumerate(
            zip((j[0] for j in jobs), pool.map(scan._window, [j[1] for j in jobs]), strict=True)
        ):
            z = max(r[4] for r in rows if r[0] < 1)
            zc = max(0.0, z - max(0.0, mu)) / max(1.0, c)
            raw, cal = best.get(key, (0.0, 0.0))
            best[key] = (max(raw, _global_z(z, trials=trials)), max(cal, _global_z(zc, trials=trials)))
            print(f"step: {period} {i + 1}/{len(jobs)}", flush=True)
    with (OUT / f"{period}_{'-'.join(map(str, masses))}.jsonl").open("w") as f:
        for (mass, lo, n, seed, acc), (raw, cal) in sorted(best.items()):
            # 2016H's frozen rule is the uncalibrated Bonferroni line; 2016G's is the calibrated one.
            zg = raw if period == "H" else cal
            row = {"period": period, "mass": mass, "dxy_lo": lo, "n": n, "seed": seed, "acceptance": acc,
                   "global_z": raw, "calibrated_global_z": cal, "found": zg >= scan.LINE}  # fmt: skip
            f.write(json.dumps(row) + "\n")


def _tally() -> None:
    cells: dict[tuple, list[bool]] = {}
    for p in sorted(OUT.glob("*.jsonl")):
        for line in p.read_text().splitlines():
            r = json.loads(line)
            cells.setdefault((r["period"], r["mass"], r["dxy_lo"], r["n"]), []).append(r["found"])
    for (period, mass, lo, n), found in sorted(cells.items()):
        print(f"RESULT 2016{period} mass {mass} dxy>{lo} N {n}: found in {sum(found)} of {len(found)}")


def main() -> None:
    """Run one period's grid (optionally only some masses), or tally every cell written so far."""
    if sys.argv[1] == "tally":
        return _tally()
    return _run(sys.argv[1], [int(a) for a in sys.argv[2:]] or list(MASSES))


if __name__ == "__main__":
    main()
