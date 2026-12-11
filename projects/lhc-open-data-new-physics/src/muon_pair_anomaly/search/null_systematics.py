"""The referee pack frozen in probe.md (2026-12-09, post hoc): alternative sideband fit forms for a spurious-signal
term, more half-sample null replicas for an empirical trials factor, and a cluster bootstrap of the frozen calibration
with a full-size same-sign transfer check. Arguments: forms h_os|h_ss|g_os|g_ss | null R (10-29) | summary."""

import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import chi2, norm

from muon_pair_anomaly.search import calibrate, cathode, run2016g_scan
from muon_pair_anomaly.search import displaced_scan as scan

OUT = Path("out/null_systematics")
FORMS = ("poly4", "poly6", "expo3")  # alternatives to cathode's quintic: polynomials of degree 4 and 6, exp(cubic)
MISFIT_P = 0.01  # an alternative whose sideband deviance has chi2 p below this is rejected by the data, not counted
NEW_NULLS = range(10, 30)  # replicas 10-29: splits 5-14, the frozen calibration's scheme continued
BOOT, BOOT_SEED = 2000, 20261209
OBSERVED = {"2016H": "h_os", "2016G": "g_os"}


def _fit_form(m: np.ndarray, *, form: str) -> tuple[float, float, int]:
    e = cathode._edges()
    n, _ = np.histogram(m, e)
    mid, w = (e[1:] + e[:-1]) / 2, np.diff(e)
    sb = (mid < cathode.SR[0]) | (mid > cathode.SR[1])
    sr = ~sb
    u = cathode._u(mid)
    deg = int(form[-1])
    v = np.vander(u, deg + 1)
    if form.startswith("poly"):
        c0 = np.linalg.lstsq(v[sb] * w[sb, None], n[sb], rcond=None)[0]

        def mu(c: np.ndarray) -> np.ndarray:
            return np.clip(v @ c * w, 1e-9, None)
    else:
        c0 = np.linalg.lstsq(v[sb], np.log(n[sb] + 1) - np.log(w[sb]), rcond=None)[0]

        def mu(c: np.ndarray) -> np.ndarray:
            return np.exp(np.clip(v @ c, -50, 50)) * w

    res = minimize(lambda c: float((mu(c)[sb] - n[sb] * np.log(mu(c)[sb])).sum()), c0, method="BFGS")
    fit = mu(res.x)
    nz = n[sb] > 0
    dev = 2 * float((fit[sb] - n[sb]).sum() + (n[sb][nz] * np.log(n[sb][nz] / fit[sb][nz])).sum())
    return float(fit[sr].sum()), dev, int(sb.sum()) - (deg + 1)


def _run(m: np.ndarray, x: np.ndarray) -> list[dict]:
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    sb = (m < cathode.SR[0]) | (m > cathode.SR[1])
    flows = cathode._flows(m[sb], x=x[sb])
    x_bkg = cathode._samples(flows, m_sb=m[sb], n=cathode.OVERSAMPLE * int((~sb).sum()))
    s_sr, s_sb = cathode._scores(x[~sb], x_bkg=x_bkg, x_sb=x[sb])
    rows = []
    for fpr in cathode.FPRS:
        cut = np.quantile(s_sb, 1 - fpr) if fpr < 1 else -np.inf
        msb, n = m[sb][s_sb >= cut], int((s_sr >= cut).sum())
        b, s = cathode._sr_bkg(msb)
        _b5, dev5, ndf5 = _fit_form(msb, form="poly5")
        alts = {f: _fit_form(msb, form=f) for f in FORMS}
        rows.append(
            {
                "fpr": fpr,
                "n": n,
                "b": b,
                "s": s,
                "z": cathode._z(float(n), b=b, s=s),
                "dev": dev5,
                "ndf": ndf5,
                "alts": alts,
            }
        )
    return rows


def _window(args: tuple[int, np.ndarray, np.ndarray]) -> tuple[int, list[dict]]:
    k, m, x = args
    torch.set_num_threads(1)
    sbl, sr, sbh = scan.windows()[k]
    cathode.set_windows(sbl, sr=sr, sbh=sbh)
    inside = (m > sbl[0]) & (m < sbh[1])
    return k, _run(m[inside], x[inside])


def _forms(sample: str) -> None:
    m, x = scan.load(sample == "h_os") if sample.startswith("h") else run2016g_scan._load(os_=sample == "g_os")
    OUT.mkdir(parents=True, exist_ok=True)
    todo = list(range(len(scan.windows())))
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool, (OUT / f"forms_{sample}.jsonl").open("w") as f:
        for k, rows in pool.map(_window, [(k, m, x) for k in todo]):
            f.write(json.dumps({"window": k, "rows": rows}) + "\n")
            print(f"step: forms {sample} window {k}", flush=True)


def _null(i: int) -> None:
    m, x = scan.load(False)
    idx = np.random.default_rng(calibrate.SEED + i // 2).permutation(len(m))
    half = idx[: len(m) // 2] if i % 2 == 0 else idx[len(m) // 2 :]
    OUT.mkdir(parents=True, exist_ok=True)
    windows = list(range(len(scan.windows())))
    calibrate._scan(m[half], x=x[half], windows=windows, seed=calibrate.SEED + i, path=OUT / f"null_{i}.jsonl")


def _pulls(paths: list[Path]) -> list[tuple[int, int, float]]:
    out = []
    for r, p in enumerate(paths):
        for line in p.read_text().splitlines():
            w = json.loads(line)
            if not calibrate._known(w["window"]):
                out += [
                    (r, w["window"], (n - b) / np.sqrt(b + s**2)) for fpr, n, b, s, _z in w["rows"] if fpr < 1 and b > 0
                ]
    return out


def _interval(a: list[float]) -> str:
    lo, hi = np.quantile(a, [0.025, 0.975])
    return f"[{lo:.3f}, {hi:.3f}]"


def _bootstrap(pulls: list[tuple[int, int, float]], *, label: str) -> tuple[tuple[float, float], tuple[float, float]]:
    rep = np.array([p[0] for p in pulls])
    win = np.array([p[1] for p in pulls])
    val = np.array([p[2] for p in pulls])
    reps, wins = np.unique(rep), np.unique(win)
    rng = np.random.default_rng(BOOT_SEED)
    cell = {(r, k): val[(rep == r) & (win == k)] for r in reps for k in wins}
    print(
        f"{label}: {len(val)} pulls, {len(reps)} replicas x {len(wins)} windows; "
        f"mean {val.mean():.3f}, std {val.std():.3f}"
    )
    bounds = {}
    for how in ("window", "replica", "two-way"):
        mus, cs = [], []
        for _ in range(BOOT):
            rs = rng.choice(reps, len(reps)) if how != "window" else reps
            ks = rng.choice(wins, len(wins)) if how != "replica" else wins
            v = np.concatenate([cell[(r, k)] for r in rs for k in ks])
            mus.append(v.mean())
            cs.append(v.std())
        print(f"  bootstrap by {how}: mean 95% {_interval(mus)}, std 95% {_interval(cs)}")
        bounds[how] = (tuple(np.quantile(mus, [0.025, 0.975])), tuple(np.quantile(cs, [0.025, 0.975])))
    per = np.array([val[win == k].mean() for k in wins])
    expect = np.sqrt(np.mean([val.std() ** 2 / (win == k).sum() for k in wins]))
    print(
        f"  per-window mean pulls: {per.min():.3f} to {per.max():.3f}, spread {per.std():.3f} against {expect:.3f} "
        f"if windows were alike"
    )
    return bounds["two-way"]


def _rows(sample: str) -> list[dict]:
    return [json.loads(line) for line in (OUT / f"forms_{sample}.jsonl").read_text().splitlines()]


def _reproduction() -> None:
    worst = 0.0
    for sample, ref in (("g_os", "os"), ("g_ss", "ss")):
        stored = {
            json.loads(line)["window"]: json.loads(line)["rows"] for line in (run2016g_scan.OUT / f"{ref}.jsonl").open()
        }
        for w in _rows(sample):
            for r, (_f, n, b, _s, _z) in zip(w["rows"], stored[w["window"]], strict=True):
                worst = max(worst, abs(r["n"] - n), abs(r["b"] - b))
    for sample, log in (("h_os", "scan2_os.log"), ("h_ss", "scan2_ss.log")):
        pattern = r"window +(\d+) .*?best at FPR ([\d.]+): (\d+) vs ([\d.]+) \+-"
        for k, fpr, n, b in re.findall(pattern, Path("out", log).read_text()):
            row = next(r for r in _rows(sample)[int(k)]["rows"] if abs(r["fpr"] - float(fpr)) < 1e-6)
            worst = max(worst, abs(row["n"] - int(n)), abs(row["b"] - float(b)) - 0.05)  # logged b has one decimal
    print(f"reproduction of the stored scans: worst count or background mismatch {worst:.3g} (void above 0.1)")


def _transfer(two_way: tuple[tuple[float, float], tuple[float, float]]) -> None:
    (mu_lo, mu_hi), (_c_lo, c_hi) = two_way
    for sample in ("h_ss", "g_ss"):
        p = [
            (r["n"] - r["b"]) / np.sqrt(r["b"] + r["s"] ** 2)
            for w in _rows(sample)
            if not calibrate._known(w["window"])
            for r in w["rows"]
            if r["fpr"] < 1 and r["b"] > 0
        ]
        mu, c = float(np.mean(p)), float(np.std(p))
        ok = mu_lo <= mu <= mu_hi and c <= c_hi
        print(f"full-size {sample}: {len(p)} pulls, mean {mu:.3f}, std {c:.3f}: transfer {'holds' if ok else 'fails'}")


def _spurious(*, mu: float, c: float, neff: float) -> None:
    trials = len(scan.windows()) * sum(f < 1 for f in cathode.FPRS)
    for sample in ("h_os", "h_ss", "g_os", "g_ss"):
        best, ratios, dropped, total = (0.0, -1, 0.0), [], 0, 0
        for w in _rows(sample):
            zs = []
            for r in w["rows"]:
                kept = [a[0] for a in r["alts"].values() if a[2] > 0 and chi2.sf(a[1], a[2]) >= MISFIT_P]
                total += len(r["alts"])
                dropped += len(r["alts"]) - len(kept)
                spur = max((abs(b - r["b"]) for b in kept), default=0.0)
                if r["fpr"] < 1:
                    ratios.append(spur / max(r["s"], 1e-9))
                    zs.append(cathode._z(float(r["n"]), b=r["b"], s=float(np.hypot(r["s"], spur))))
            z = max(zs)
            if not calibrate._known(w["window"]) and z > best[0]:
                best = (z, w["window"], max(r["z"] for r in w["rows"] if r["fpr"] < 1))
            if w["window"] in (8, 9, 19):
                print(
                    f"  {sample} window {w['window']}: best local Z {z:.2f} with the spurious term, "
                    f"{max(r['z'] for r in w['rows'] if r['fpr'] < 1):.2f} without"
                )
        zc = max(0.0, best[0] - max(0.0, mu)) / max(1.0, c)
        bonf = min(1.0, trials * norm.sf(zc))
        emp = 1 - (1 - norm.sf(zc)) ** neff
        print(
            f"{sample}: spurious term / fit error median {np.median(ratios):.2f}, 90% {np.quantile(ratios, 0.9):.2f}; "
            f"{dropped} of {total} alternative fits rejected as misfits; best non-Upsilon local Z {best[0]:.2f} in "
            f"window {best[1]} ({best[2]:.2f} without); calibrated {zc:.2f}, global Z Bonferroni "
            f"{norm.isf(bonf) if bonf < 0.5 else 0.0:.2f}, empirical {norm.isf(emp) if emp < 0.5 else 0.0:.2f}"
        )


def _trials(*, mu: float, c: float) -> float:
    paths = sorted(calibrate.OUT.glob("null_*.jsonl")) + [OUT / f"null_{i}.jsonl" for i in NEW_NULLS]
    maxima = []
    for p in paths:
        zs = [
            max(0.0, r[4] - max(0.0, mu)) / max(1.0, c)
            for line in p.read_text().splitlines()
            if not calibrate._known((w := json.loads(line))["window"])
            for r in w["rows"]
            if r[0] < 1
        ]
        maxima.append(max(zs))
    z = np.array(maxima)

    def nll(log_n: float) -> float:
        n = np.exp(log_n)
        return -float((np.log(n) + (n - 1) * np.log1p(-norm.sf(z)) + norm.logpdf(z)).sum())

    neff = float(np.exp(minimize(lambda a: nll(a[0]), [np.log(20.0)], method="Nelder-Mead").x[0]))
    print(
        f"null maxima of calibrated local Z over {len(z)} replicas: median {np.median(z):.2f}, max {z.max():.2f}; "
        f"effective trials {neff:.1f} against Bonferroni's {len(scan.windows()) * sum(f < 1 for f in cathode.FPRS)}"
    )
    for period, sample in OBSERVED.items():
        obs = max(
            max(0.0, r["z"] - max(0.0, mu)) / max(1.0, c)
            for w in _rows(sample)
            if not calibrate._known(w["window"])
            for r in w["rows"]
            if r["fpr"] < 1
        )
        k = int((z >= obs).sum())
        print(
            f"{period} opposite-sign best calibrated local Z {obs:.2f}: {k} of {len(z)} null replicas reach it "
            f"(empirical global p {(k + 1) / (len(z) + 1):.2f})"
        )
    return neff


def _summary() -> None:
    _reproduction()
    two_way = _bootstrap(_pulls(sorted(calibrate.OUT.glob("null_*.jsonl"))), label="frozen calibration")
    (mu_lo, mu_hi), _ = two_way
    print(f"fit unbiased within the frozen bound 0.5 over the two-way 95% interval: {mu_lo > -0.5 and mu_hi < 0.5}")
    _bootstrap(
        _pulls(sorted(calibrate.OUT.glob("null_*.jsonl")) + [OUT / f"null_{i}.jsonl" for i in NEW_NULLS]),
        label="all 30 replicas",
    )
    _transfer(two_way)
    mu, c = run2016g_scan._calibration()
    _spurious(mu=mu, c=c, neff=_trials(mu=mu, c=c))


def main() -> None:
    """Fit the alternative forms on one sample, scan one new null replica, or summarise the pack."""
    if sys.argv[1] == "summary":
        return _summary()
    return _forms(sys.argv[2]) if sys.argv[1] == "forms" else _null(int(sys.argv[2]))


if __name__ == "__main__":
    ok = (sys.argv[1:] == ["summary"]) or (
        len(sys.argv) == 3
        and (
            (sys.argv[1] == "forms" and sys.argv[2] in ("h_os", "h_ss", "g_os", "g_ss"))
            or (sys.argv[1] == "null" and sys.argv[2].isdigit() and int(sys.argv[2]) in NEW_NULLS)
        )
    )
    main() if ok else sys.exit("usage: null_systematics.py forms h_os|h_ss|g_os|g_ss | null R (10-29) | summary")
