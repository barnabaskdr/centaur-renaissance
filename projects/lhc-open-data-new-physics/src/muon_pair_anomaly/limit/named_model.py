"""Named-model 95% CL limit, frozen in probe.md before any injection: CMS open H -> XX -> 2mu2j simulation injected
into the 2016H and 2016G opposite-sign pairs, the frozen scan retrained in the windows holding the signal mass, the
calibrated statistic combined over both periods and compared with the uninjected one. Arguments: ladder POINT | verdict
POINT; one JSON per injection goes to out/named_limit/, so a stopped run resumes."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from threadpoolctl import threadpool_limits

from muon_pair_anomaly.limit import signal_skim
from muon_pair_anomaly.search import calibrate, cathode, run2016g_scan
from muon_pair_anomaly.search import displaced_scan as scan

OUT = Path("out/named_limit")
LUMI = {"H": 8.74, "G": 7.65}  # fb^-1, DoubleMuon 2016H and 2016G golden JSON
MASS = {"mh125_mx20": 20.0, "mh200_mx50": 50.0}  # GeV, the generated long-lived scalar mass
GENERATED = {"mh125_mx20": 199_000, "mh200_mx50": 100_000}  # every event in the records, all with one genWeight sign
SIZES = (25, 50, 100, 200, 400, 800, 1600)  # injected selected events over both periods, in lumi shares
START = 200  # the walk's first size, near the reach grid's per-period 75-300 events
PARALLEL = 8  # injections at once, one process each
SEEDS = 20
EXCLUDED = 19  # of SEEDS injections must beat the observed statistic for a size to be excluded at 95% CL
SEED = 20261208


def _data(period: str) -> tuple[np.ndarray, np.ndarray]:
    return scan.load(True) if period == "H" else run2016g_scan._load(os_=True)


def _signal(point: str) -> tuple[np.ndarray, np.ndarray]:
    c = signal_skim.selected(table=pq.read_table(signal_skim.OUT / f"{point}.parquet"))
    return c["mass"], scan._features(c)


def statistic(*, rows: list[list[float]], mu: float, c: float) -> float:
    """The calibrated local Z of a window's best working point below FPR 1, as the 2016G rule scores it."""
    return max(max(0.0, r[4] - max(0.0, mu)) / max(1.0, c) for r in rows if r[0] < 1)


def _run(args: tuple[str, int, int]) -> None:
    point, n, j = args
    # PARALLEL workers share the cores; default OpenMP and torch pools spun at barriers, ~1 h per injection
    torch.set_num_threads(1)
    threadpool_limits(limits=1)
    if (OUT / f"{point}_n{n}_s{j}.json").exists():
        return
    ms, xs = _signal(point)
    holding = [k for k, w in enumerate(scan.windows()) if w[1][0] < MASS[point] < w[1][1]]
    rng = np.random.default_rng(SEED + 1000 * j + n)
    pick = rng.permutation(len(ms))
    seed = cathode.SEED if n == 0 else SEED + j
    OUT.mkdir(parents=True, exist_ok=True)
    shares = {p: round(n * LUMI[p] / sum(LUMI.values())) for p in LUMI}
    rec = {"point": point, "n": n, "seed": j, "periods": {}}
    start = 0
    for period, n_p in shares.items():
        m, x = _data(period)
        idx = pick[start : start + n_p]
        start += n_p
        m, x = np.r_[m, ms[idx]], np.r_[x, xs[idx]]
        res = [calibrate._window((k, m, x, seed)) for k in holding]
        rec["periods"][period] = {"injected": n_p, "windows": {k: rows for k, _, _, rows in res}}
        print(f"step: {point} N {n} seed {j} {period} done", flush=True)
    (OUT / f"{point}_n{n}_s{j}.json").write_text(json.dumps(rec))


def _combined(rec: dict, *, mu: float, c: float) -> float:
    per = [max(statistic(rows=r, mu=mu, c=c) for r in p["windows"].values()) for p in rec["periods"].values()]
    return float(sum(per) / np.sqrt(len(per)))


def _excluded(point: str, *, n: int, obs: float, mu: float, c: float) -> bool:
    with ProcessPoolExecutor(PARALLEL) as pool:
        list(pool.map(_run, [(point, n, j) for j in range(SEEDS)]))
    recs = [json.loads((OUT / f"{point}_n{n}_s{j}.json").read_text()) for j in range(SEEDS)]
    above = sum(_combined(r, mu=mu, c=c) > obs for r in recs)
    print(f"step: {point} N {n}: {above} of {SEEDS} injections above the observed {obs:.2f}", flush=True)
    return above >= EXCLUDED


def _ladder(point: str) -> None:
    mu, c = run2016g_scan._calibration()
    _run((point, 0, 0))
    obs = _combined(json.loads((OUT / f"{point}_n0_s0.json").read_text()), mu=mu, c=c)
    i = SIZES.index(START)
    if _excluded(point, n=SIZES[i], obs=obs, mu=mu, c=c):
        while i > 0 and _excluded(point, n=SIZES[i - 1], obs=obs, mu=mu, c=c):
            i -= 1
    else:
        while i + 1 < len(SIZES) and not _excluded(point, n=SIZES[i + 1], obs=obs, mu=mu, c=c):
            i += 1
    _verdict(point)


def _verdict(point: str) -> None:
    mu, c = run2016g_scan._calibration()
    obs = _combined(json.loads((OUT / f"{point}_n0_s0.json").read_text()), mu=mu, c=c)
    eff = len(_signal(point)[0]) / GENERATED[point]
    print(
        f"{point}: observed combined statistic {obs:.2f}; selection efficiency {eff:.4f}; calibration {mu:.3f}, {c:.3f}"
    )
    for n in SIZES:
        recs = [json.loads(p.read_text()) for p in sorted(OUT.glob(f"{point}_n{n}_s*.json"))]
        if len(recs) < SEEDS:
            continue
        above = sum(_combined(r, mu=mu, c=c) > obs for r in recs)
        print(f"{point} N {n}: {above} of {len(recs)} injections above the observed statistic")
        if above >= EXCLUDED:
            limit = n / (eff * sum(LUMI.values()))
            print(f"LIMIT {point}: N95 {n} selected events; sigma x B(H -> XX -> 2mu2j) < {limit:.1f} fb at 95% CL")
            return
    print(f"LIMIT {point}: none, no size on disk is excluded")


def main() -> None:
    """Walk the frozen size ladder for one signal point, or print its limit from the injections on disk."""
    return _verdict(sys.argv[2]) if sys.argv[1] == "verdict" else _ladder(sys.argv[2])


if __name__ == "__main__":
    main() if len(sys.argv) == 3 and sys.argv[1] in ("ladder", "verdict") and sys.argv[2] in MASS else sys.exit(
        "usage: named_model.py ladder|verdict POINT"
    )
