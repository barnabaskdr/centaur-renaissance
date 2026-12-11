"""Frequentist CLs limit on the named models, frozen in probe.md before any toy runs: Poisson-bootstrap background
replicas of 2016H and 2016G, with and without Poisson-drawn signal, each rescanned under a fresh seed with duplicated
events kept in one classifier fold; observed and expected (median, 16-84%) exclusions from the toys' statistic.
Arguments: toys POINT | verdict POINT; one JSON per toy goes to out/cls_limit/, so a stopped run resumes."""

import itertools
import json
import sys
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from muon_pair_anomaly.limit import named_model as nm
from muon_pair_anomaly.search import calibrate, cathode, run2016g_scan
from muon_pair_anomaly.search import displaced_scan as scan

OUT = Path("out/cls_limit")
SIZES = (50, 100, 200, 400)  # mean injected selected events over both periods, in lumi shares
BKG_TOYS, SIG_TOYS = 100, 50  # background-only replicas per point; signal-plus-background replicas per size
PARALLEL = 4  # 8 workers passed memguard's 4 GB agent-tree cap; toys are seeded, so the count changes no result
SEED = 20261209
CL = 0.05


class _GroupedFolds:
    """StratifiedKFold's interface, grouping identical rows so bootstrap copies share a fold."""

    def __init__(self, n_splits: int, *, shuffle: bool, random_state: int) -> None:
        self.inner = StratifiedGroupKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)

    def split(self, *data: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield train and test indices for cathode's positional (features, labels) call."""
        xs, ys = data
        return self.inner.split(xs, ys, groups=np.unique(xs, axis=0, return_inverse=True)[1].ravel())


def _toy(args: tuple[str, int, int]) -> None:
    point, n, j = args
    path = OUT / f"{point}_n{n}_t{j}.json"
    if path.exists():
        return
    torch.set_num_threads(1)
    threadpool_limits(limits=1)
    vars(cathode)["StratifiedKFold"] = _GroupedFolds
    ms, xs = nm._signal(point)
    holding = [k for k, w in enumerate(scan.windows()) if w[1][0] < nm.MASS[point] < w[1][1]]
    rng = np.random.default_rng(SEED + 1000 * (SIZES.index(n) + 1 if n else 0) + j)
    pick, start = rng.permutation(len(ms)), 0
    rec = {"point": point, "n": n, "toy": j, "periods": {}}
    for period, lumi in nm.LUMI.items():
        m, x = nm._data(period)
        copies = rng.poisson(1.0, size=len(m))
        m, x = np.repeat(m, copies), np.repeat(x, copies, axis=0)
        n_p = int(rng.poisson(n * lumi / sum(nm.LUMI.values()))) if n else 0
        idx = pick[start : start + n_p]
        start += n_p
        m, x = np.r_[m, ms[idx]], np.r_[x, xs[idx]]
        res = [calibrate._window((k, m, x, SEED + 7919 * j + n)) for k in holding]
        rec["periods"][period] = {"injected": n_p, "windows": {k: rows for k, _, _, rows in res}}
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))
    print(f"step: {point} N {n} toy {j} done", flush=True)


def _toys(point: str) -> None:
    jobs = [(point, 0, j) for j in range(BKG_TOYS)] + [(point, n, j) for n in SIZES for j in range(SIG_TOYS)]
    with ProcessPoolExecutor(PARALLEL) as pool:
        list(pool.map(_toy, jobs))
    _verdict(point)


def _q(point: str, *, n: int, mu: float, c: float) -> np.ndarray:
    recs = [json.loads(p.read_text()) for p in sorted(OUT.glob(f"{point}_n{n}_t*.json"))]
    return np.array([nm._combined(r, mu=mu, c=c) for r in recs])


def _limit(*, qb: np.ndarray, qsb: dict[int, np.ndarray], q0: float) -> tuple[str, float | None]:
    cls = {n: float(np.mean(q <= q0)) / max(float(np.mean(qb <= q0)), 1e-9) for n, q in qsb.items()}
    text = ", ".join(f"N {n} CLs {v:.3f}" for n, v in cls.items())
    for lo, hi in itertools.pairwise(SIZES):
        if cls[lo] >= CL > cls[hi]:
            lg = {k: np.log(max(cls[k], 0.5 / SIG_TOYS)) for k in (lo, hi)}  # an empty tail counts as half a toy
            t = (lg[lo] - np.log(CL)) / (lg[lo] - lg[hi])
            return text, float(np.exp(np.log(lo) + t * (np.log(hi) - np.log(lo))))
    return text, float(SIZES[0]) if cls[SIZES[0]] < CL else None


def _verdict(point: str) -> None:
    mu, c = run2016g_scan._calibration()
    obs = nm._combined(json.loads((nm.OUT / f"{point}_n0_s0.json").read_text()), mu=mu, c=c)
    eff = len(nm._signal(point)[0]) / nm.GENERATED[point]
    qb = _q(point, n=0, mu=mu, c=c)
    qsb = {n: _q(point, n=n, mu=mu, c=c) for n in SIZES}
    print(f"{point}: observed {obs:.2f}; toys b {len(qb)}, s+b {[len(q) for q in qsb.values()]}; efficiency {eff:.4f}")
    print(f"{point}: background-only statistic median {np.median(qb):.2f}, 16-84% {np.quantile(qb, 0.16):.2f} to "
          f"{np.quantile(qb, 0.84):.2f}; P(q_b >= observed) {np.mean(qb >= obs):.3f}")  # fmt: skip
    for label, q0 in (("observed", obs), ("expected -1sd", np.quantile(qb, 0.16)), ("expected median", np.median(qb)),
                      ("expected +1sd", np.quantile(qb, 0.84))):  # fmt: skip
        text, n95 = _limit(qb=qb, qsb=qsb, q0=float(q0))
        lim = f"sigma x B < {n95 / (eff * sum(nm.LUMI.values())):.1f} fb (N95 {n95:.0f})" if n95 else "none in range"
        print(f"LIMIT {point} {label}: {lim}; {text}")


def main() -> None:
    """Run the frozen CLs toys for one signal point, or print its limits from the toys on disk."""
    return _verdict(sys.argv[2]) if sys.argv[1] == "verdict" else _toys(sys.argv[2])


if __name__ == "__main__":
    main() if len(sys.argv) == 3 and sys.argv[1] in ("toys", "verdict") and sys.argv[2] in nm.MASS else sys.exit(
        "usage: cls.py toys|verdict POINT"
    )
