"""Reach and limits of the jet-pair null under the refrozen rule (three features, Upsilon masked): a mass x size grid
injected into one period's opposite-sign jet pairs under five fresh seeds, rescanned in the windows holding its mass;
and a counting CLs limit on signal events per window with no classifier cut. Arguments: H|G [MASS...] (JSONL rows
into out/jet_reach/), tally (found in k of 5 per cell), or limits (from the logged opposite-sign scans)."""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm, poisson

from muon_pair_anomaly.limit import named_model as nm
from muon_pair_anomaly.search import cathode, upsilon_diagnosis
from muon_pair_anomaly.search import displaced_scan as scan
from muon_pair_anomaly.search import jet_pair_scan as jet

OUT = Path("out/jet_reach")
MASSES = (12, 18, 25, 35, 45)  # GeV
SIZES = (75, 150, 300)  # injected events per period; 300 at 25 GeV was the frozen controls' size
SEEDS = (101, 102, 103, 104, 105)  # added to jet.SEED; disjoint from the frozen controls' seed
OS_SCANS = {"H": "out/upsilon_diag/confirm_os_2016H.jsonl", "G": "out/upsilon_diag/os_2016G.jsonl"}
CL = 0.05


def _inject(m: np.ndarray, *, x: np.ndarray, mass: float, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ms = rng.normal(mass, jet.SIG_WIDTH * mass, n)
    pt = np.log(jet.SIG_PT) + 0.3 * rng.standard_normal(n)
    ip = x[rng.integers(len(x), size=n)][:, 1:3]
    return np.r_[m, ms], np.r_[x, np.column_stack([pt, ip])]


def _global_z(z: float, *, trials: int) -> float:
    p = min(1.0, trials * norm.sf(z))
    return float(norm.isf(p)) if p < 0.5 else 0.0


def _run(period: str, masses: list[int]) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    m0, x0 = jet.load(os_=True, period=period)
    x0 = x0[:, :3]
    ws = scan.windows()
    trials = len(ws) * sum(f < 1 for f in cathode.FPRS)
    jobs = []
    for mass in masses:
        holding = [k for k, w in enumerate(ws) if w[1][0] < mass < w[1][1]]
        for n in SIZES:
            for s in SEEDS:
                m, x = _inject(m0, x=x0, mass=mass, n=n, seed=jet.SEED + s)
                jobs += [((mass, n, s), (k, m, x, True)) for k in holding]
    best: dict[tuple, float] = {}
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(min(jet.WORKERS, (os.cpu_count() or 2) - 2)) as pool:
        for i, (key, (_, _, _, rows)) in enumerate(
            zip((j[0] for j in jobs), pool.map(upsilon_diagnosis._window, [j[1] for j in jobs]), strict=True)
        ):
            best[key] = max(best.get(key, 0.0), _global_z(upsilon_diagnosis._best(rows)[4], trials=trials))
            print(f"step: {period} {i + 1}/{len(jobs)}", flush=True)
    with (OUT / f"{period}_{'-'.join(map(str, masses))}.jsonl").open("w") as f:
        for (mass, n, s), zg in sorted(best.items()):
            f.write(json.dumps({"period": period, "mass": mass, "n": n, "seed": s, "global_z": zg,
                                "found": zg >= upsilon_diagnosis.LINE}) + "\n")  # fmt: skip


def _tally() -> None:
    cells: dict[tuple, list[bool]] = {}
    for p in sorted(OUT.glob("*.jsonl")):
        for line in p.read_text().splitlines():
            r = json.loads(line)
            cells.setdefault((r["period"], r["mass"], r["n"]), []).append(r["found"])
    for (period, mass, n), found in sorted(cells.items()):
        print(f"RESULT 2016{period} mass {mass} N {n}: found in {sum(found)} of {len(found)}")


def _cls(s: float, *, n: int, b: float, sb: float) -> float:
    bs = np.clip(b + sb * norm.ppf(np.linspace(0.005, 0.995, 199)), 1e-3, None)  # background prior, Gaussian
    return float(np.mean(poisson.cdf(n, bs + s)) / np.mean(poisson.cdf(n, bs)))


def _n95(*, n: int, b: float, sb: float) -> float:
    return brentq(lambda s: _cls(s, n=n, b=b, sb=sb) - CL, 0.0, 20 * (n + 5 * sb + 10))


def _limits() -> None:
    ws = scan.windows()
    for period, path in OS_SCANS.items():
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            if r["window"] in upsilon_diagnosis.UPSILON:
                continue
            _, n, b, sb, _ = r["rows"][0]
            obs, exp = _n95(n=n, b=b, sb=sb), _n95(n=round(b), b=b, sb=sb)
            sr = ws[r["window"]][1]
            print(f"LIMIT 2016{period} window {r['window']:2d} SR {sr[0]:.2f}-{sr[1]:.2f} GeV: {n} vs {b:.1f} +- "
                  f"{sb:.1f}; N95 observed {obs:.0f} (expected {exp:.0f}), sigma x B x A x eff < "
                  f"{obs / nm.LUMI[period]:.0f} fb")  # fmt: skip


def main() -> None:
    """Run one period's grid (optionally only some masses), tally every cell written, or print the counting limits."""
    if sys.argv[1] == "tally":
        return _tally()
    if sys.argv[1] == "limits":
        return _limits()
    return _run(sys.argv[1], [int(a) for a in sys.argv[2:]] or list(MASSES))


if __name__ == "__main__":
    main() if len(sys.argv) >= 2 and sys.argv[1] in ("H", "G", "tally", "limits") else sys.exit(
        "usage: jet_pair_reach.py H|G [MASS...] | tally | limits"
    )
