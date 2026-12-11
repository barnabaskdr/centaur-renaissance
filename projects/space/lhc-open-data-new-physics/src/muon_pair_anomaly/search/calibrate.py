"""Calibrate the frozen displaced-pair scan on 2016H same-sign pairs, frozen in probe.md before Run2016G is read: the
fit's SR pull at every window and working point over k-fold half-sample pseudo-experiments, and ten seeds of the
300-event 25 GeV injection. Arguments: null R (0-9) | inject J (0-9) | summary; rows go to out/calibration/."""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import norm

from muon_pair_anomaly.search import cathode, injection_reach
from muon_pair_anomaly.search import displaced_scan as scan

OUT = Path("out/calibration")
REPLICAS, SEEDS = 10, 10  # half-sample null scans (5 random splits x 2 halves); injection seeds
SEED = 20261207
MEAN_MAX = 0.5  # |mean null pull| at or above this voids the fit form, and 2016G is not run


def _window(args: tuple[int, np.ndarray, np.ndarray, int]) -> tuple[int, int, int, list]:
    k, m, x, seed = args
    vars(cathode)["SEED"] = seed  # flows and BDTs retrained under a fresh seed; the frozen module types it Literal
    return scan._window((k, m, x))


def _scan(m: np.ndarray, *, x: np.ndarray, windows: list[int], seed: int, path: Path) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(min(len(windows), max(1, (os.cpu_count() or 2) - 2))) as pool, path.open("w") as f:
        for k, n_sb, n_sr, rows in pool.map(_window, [(k, m, x, seed) for k in windows]):
            f.write(json.dumps({"window": k, "n_sb": n_sb, "n_sr": n_sr, "rows": rows}) + "\n")
            print(f"have window {k} of {path.stem}", flush=True)


def _known(k: int) -> bool:
    sr = scan.windows()[k][1]
    return sr[0] < scan.KNOWN[1] and sr[1] > scan.KNOWN[0]


def _summary() -> None:
    pulls = []
    for p in sorted(OUT.glob("null_*.jsonl")):
        for line in p.read_text().splitlines():
            w = json.loads(line)
            if not _known(w["window"]):
                pulls += [(n - b) / np.sqrt(b + s**2) for fpr, n, b, s, _z in w["rows"] if fpr < 1 and b > 0]
    mu, c = float(np.mean(pulls)), float(np.std(pulls))
    print(f"null: {len(pulls)} pulls from {len(list(OUT.glob('null_*.jsonl')))} replicas, mean {mu:.3f}, std {c:.3f}")
    print(
        f"fit check (|mean| < {MEAN_MAX}): {'pass' if abs(mu) < MEAN_MAX else 'fail'}; 2016G Z scaled by {max(1, c):.3f}"
    )
    trials = len(scan.windows()) * sum(f < 1 for f in cathode.FPRS)
    found = 0
    for p in sorted(OUT.glob("inject_*.jsonl")):
        best = 0.0
        for line in p.read_text().splitlines():
            for _fpr, _n, _b, _s, z in json.loads(line)["rows"]:
                zc = max(0.0, z - max(0.0, mu)) / max(1.0, c)
                pg = min(1.0, trials * norm.sf(zc))
                best = max(best, float(norm.isf(pg)) if pg < 0.5 else 0.0)
        found += best >= scan.LINE
        print(f"{p.stem}: best calibrated global Z {best:.2f}")
    print(f"injections found at the calibrated line: {found} of {len(list(OUT.glob('inject_*.jsonl')))}")


def main() -> None:
    """Run one null replica or one injection seed, or summarise those on disk."""
    mode = sys.argv[1]
    if mode == "summary":
        return _summary()
    i = int(sys.argv[2])
    m, x = scan.load(False)
    if mode == "null":
        idx = np.random.default_rng(SEED + i // 2).permutation(len(m))
        half = idx[: len(m) // 2] if i % 2 == 0 else idx[len(m) // 2 :]
        windows = list(range(len(scan.windows())))
        return _scan(m[half], x=x[half], windows=windows, seed=SEED + i, path=OUT / f"null_{i}.jsonl")
    vars(scan)["SEED"] = SEED + 1000 + i  # injection_reach.inject draws its events from scan.SEED
    m, x = injection_reach.inject(m, x, mass=scan.SIG_MASS, dxy=scan.SIG_DXY, n=scan.SIG_N)
    holding = [k for k, w in enumerate(scan.windows()) if w[1][0] < scan.SIG_MASS < w[1][1]]
    return _scan(m, x=x, windows=holding, seed=SEED + 100 + i, path=OUT / f"inject_{i}.jsonl")


if __name__ == "__main__":
    main() if (sys.argv[1:2] == ["summary"] and len(sys.argv) == 2) or (
        len(sys.argv) == 3 and sys.argv[1] in ("null", "inject")
    ) else sys.exit("usage: calibrate.py null R | inject J | summary")
