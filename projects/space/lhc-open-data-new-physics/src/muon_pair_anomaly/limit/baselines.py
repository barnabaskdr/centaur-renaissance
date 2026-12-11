"""The cost of agnosticism, frozen in probe.md after the CLs limits: the same CLs toys rescored with the sideband mass
fit alone and with a classifier trained on the simulated signal, cross-fitted in halves, and their N95 set against
CATHODE's. Argument: POINT; prints the fit-only replay check and each baseline's observed and expected limits."""

import json
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from muon_pair_anomaly.limit import cls
from muon_pair_anomaly.limit import named_model as nm
from muon_pair_anomaly.search import cathode, run2016g_scan
from muon_pair_anomaly.search import displaced_scan as scan

MODELS = 5  # classifiers averaged per cross-fit half
SEED = 20261210


def _scores(*, m: np.ndarray, x: np.ndarray, ms: np.ndarray, xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    half_d, half_s = rng.integers(2, size=len(m)), rng.integers(2, size=len(ms))
    sb = (m < cathode.SR[0]) | (m > cathode.SR[1])
    sd, ss = np.zeros(len(m)), np.zeros(len(ms))
    for h in (0, 1):
        tr_d, tr_s = sb & (half_d == h), half_s == h
        xt = np.r_[x[tr_d], xs[tr_s]]
        yt = np.r_[np.zeros(tr_d.sum()), np.ones(tr_s.sum())]
        w = np.where(yt == 1, tr_d.sum() / max(tr_s.sum(), 1), 1.0)
        for j in range(MODELS):
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=15, early_stopping=True,
                                                 validation_fraction=0.2, random_state=SEED + 100 * h + j)  # fmt: skip
            clf.fit(xt, yt, sample_weight=w)
            sd[half_d != h] += clf.predict_proba(x[half_d != h])[:, 1] / MODELS
            ss[half_s != h] += clf.predict_proba(xs[half_s != h])[:, 1] / MODELS
    return sd, ss


def _rows(*, m: np.ndarray, s: np.ndarray) -> list[tuple[float, int, float, float, float]]:
    sb = (m < cathode.SR[0]) | (m > cathode.SR[1])
    rows = []
    for fpr in cathode.FPRS:
        cut = np.quantile(s[sb], 1 - fpr) if fpr < 1 else -np.inf
        keep = s >= cut
        b, err = cathode._sr_bkg(m[sb & keep])
        n = int((keep & ~sb).sum())
        rows.append((fpr, n, b, err, cathode._z(float(n), b=b, s=err)))
    return rows


def _prepared(point: str) -> dict:
    ms, xs = nm._signal(point)
    holding = [k for k, w in enumerate(scan.windows()) if w[1][0] < nm.MASS[point] < w[1][1]]
    out = {}
    for period in nm.LUMI:
        m, x = nm._data(period)
        for k in holding:
            sbl, sr, sbh = scan.windows()[k]
            cathode.set_windows(sbl, sr=sr, sbh=sbh)
            ind, ins = (m > sbl[0]) & (m < sbh[1]), (ms > sbl[0]) & (ms < sbh[1])
            sd, ss_in = _scores(m=m[ind], x=x[ind], ms=ms[ins], xs=xs[ins])
            ss = np.full(len(ms), np.nan)
            ss[ins] = ss_in
            out[period, k] = {"ind": ind, "sd": sd, "ss": ss, "m": m}
    return out


def _toy(point: str, *, n: int, j: int, prep: dict) -> tuple[dict[str, float], list[tuple[str, int, int, float]]]:
    ms, _ = nm._signal(point)
    rng = np.random.default_rng(cls.SEED + 1000 * (cls.SIZES.index(n) + 1 if n else 0) + j)
    pick, start = rng.permutation(len(ms)), 0
    per: dict[str, list[float]] = {"fit": [], "supervised": []}
    replay = []
    for period, lumi in nm.LUMI.items():
        keys = [k for p, k in prep if p == period]
        m_all = prep[period, keys[0]]["m"]
        copies = rng.poisson(1.0, size=len(m_all)) if j >= 0 else np.ones(len(m_all), dtype=int)
        n_p = int(rng.poisson(n * lumi / sum(nm.LUMI.values()))) if n else 0
        idx = pick[start : start + n_p]
        start += n_p
        best = {"fit": 0.0, "supervised": 0.0}
        for k in keys:
            w = prep[period, k]
            sbl, sr, sbh = scan.windows()[k]
            cathode.set_windows(sbl, sr=sr, sbh=sbh)
            c = copies[w["ind"]]
            sig = idx[~np.isnan(w["ss"][idx])]
            rows = _rows(m=np.r_[np.repeat(m_all[w["ind"]], c), ms[sig]], s=np.r_[np.repeat(w["sd"], c), w["ss"][sig]])
            replay.append((period, k, rows[0][1], rows[0][2]))
            best["fit"] = max(best["fit"], rows[0][4])
            best["supervised"] = max(best["supervised"], *(r[4] for r in rows if r[0] < 1))
        for key in per:
            per[key].append(best[key])
    return {key: float(sum(v) / np.sqrt(len(v))) for key, v in per.items()}, replay


def main() -> None:
    """Replay-check the fit-only rows against the CATHODE toys and print both baselines' CLs limits beside CATHODE's."""
    point = sys.argv[1]
    prep = _prepared(point)
    mu, c = run2016g_scan._calibration()
    jobs = [(0, j) for j in range(cls.BKG_TOYS)] + [(n, j) for n in cls.SIZES for j in range(cls.SIG_TOYS)]
    q: dict[str, dict[int, list[float]]] = {"fit": {}, "supervised": {}, "cathode": {}}
    worst = 0.0
    for n, j in jobs:
        stats, replay = _toy(point, n=n, j=j, prep=prep)
        rec = json.loads((cls.OUT / f"{point}_n{n}_t{j}.json").read_text())
        for period, k, n_sr, b in replay:
            fpr, n0, b0, *_ = rec["periods"][period]["windows"][str(k)][0]
            worst = max(worst, abs(n_sr - n0) + abs(b - b0) / max(b0, 1.0)) if fpr == 1 else np.inf
        for key, v in stats.items():
            q[key].setdefault(n, []).append(v)
        q["cathode"].setdefault(n, []).append(nm._combined(rec, mu=mu, c=c))
    obs, replay = _toy(point, n=0, j=-1, prep=prep)
    data = json.loads((nm.OUT / f"{point}_n0_s0.json").read_text())
    for period, k, n_sr, b in replay:
        fpr, n0, b0, *_ = data["periods"][period]["windows"][str(k)][0]
        worst = max(worst, abs(n_sr - n0) + abs(b - b0) / max(b0, 1.0)) if fpr == 1 else np.inf
    obs["cathode"] = nm._combined(data, mu=mu, c=c)
    print(f"{point}: fit-only replay worst mismatch {worst:.2e} (count difference plus relative background); "
          f"{'pass' if worst < 1e-6 else 'VOID'}")  # fmt: skip
    eff = len(nm._signal(point)[0]) / nm.GENERATED[point]
    n95 = {}
    for key in ("cathode", "fit", "supervised"):
        qb = np.array(q[key][0])
        qsb = {n: np.array(q[key][n]) for n in cls.SIZES}
        for label, q0 in (("observed", obs[key]), ("expected -1sd", np.quantile(qb, 0.16)),
                          ("expected median", np.median(qb)), ("expected +1sd", np.quantile(qb, 0.84))):  # fmt: skip
            text, lim = cls._limit(qb=qb, qsb=qsb, q0=float(q0))
            n95[key, label] = lim
            xs = f"sigma x B < {lim / (eff * sum(nm.LUMI.values())):.1f} fb (N95 {lim:.0f})" if lim else "none in range"
            print(f"LIMIT {point} {key} {label}: q0 {q0:.2f}; {xs}; {text}")
    for key in ("fit", "supervised"):
        for label in ("observed", "expected median"):
            a, b = n95[key, label], n95["cathode", label]
            print(
                f"RATIO {point} {key}/cathode {label}: {a / b:.2f}" if a and b else f"RATIO {point} {key} {label}: n/a"
            )


if __name__ == "__main__":
    main() if len(sys.argv) == 2 and sys.argv[1] in nm.MASS else sys.exit("usage: baselines.py POINT")
