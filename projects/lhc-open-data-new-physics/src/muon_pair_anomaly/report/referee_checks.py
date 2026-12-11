"""Post-hoc checks the cold reads of note.md asked for, none preregistered: yields (cut flow and spectra), spurious
(uncut SR count against its sideband fit), corr (log pT-mass correlation), inject (reach signals into opposite-sign
pairs, or same-sign under new seeds), kin (muons decayed and selected) and rescale (fit uncertainty times pull spread).
Arguments: yields|spurious|corr|inject os|seeds|kin|rescale"""

import csv
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import norm, spearmanr

from muon_pair_anomaly.search import cathode
from muon_pair_anomaly.search import displaced_scan as scan

OUT = Path("out/check-2026-11-30")
# Table 1's reach per (mass, displacement): the smallest size that reached the line, from out/reach_grid.txt.
REACH = {(12, 5): 75, (12, 20): 75, (18, 5): 150, (18, 20): 75, (25, 5): 150, (25, 20): 150, (35, 5): 300,
         (35, 20): 75, (45, 5): 150, (45, 20): 75}  # fmt: skip
SEEDS = (1, 2)  # added to scan.SEED for the repeat injections
KIN_SIZES = (300, 150, 75, 40)
KIN_OS_SIZES = (150, 75)  # opposite-sign pairs, at the sizes that bound most same-sign reaches
PULL_SD = 0.78  # opposite-sign pulls' standard deviation, from spurious
PARENT_ETA = 2.0  # |eta| bound of the injected parent, drawn uniform; muons then need |eta| < 2.4 as in the skim


def _raw() -> dict[str, np.ndarray]:
    return {k: np.asarray(v) for k, v in pq.read_table("dl/data/skim_disp2_2016H").to_pydict().items()}


def yields() -> None:
    """Print the cut flow and |eta| range, and write out the opposite- and same-sign mass spectra after all cuts."""
    c = _raw()
    dphi = np.abs((c["mu0_phi"] - c["mu1_phi"] + np.pi) % (2 * np.pi) - np.pi)
    steps = [("skim: trigger, two loose muons, both |dxy|/sigma > 3, 4-90 GeV", np.ones(len(dphi), bool))]
    steps.append(("pT > 17 and 8 GeV", steps[-1][1] & (c["mu0_pt"] > 17) & (c["mu1_pt"] > 8)))
    steps.append(("both |dxy|/sigma > 5", steps[-1][1] & (c["mu0_dxysig"] > 5) & (c["mu1_dxysig"] > 5)))
    steps.append((f"|dphi| < {scan.DPHI_MAX}", steps[-1][1] & (dphi < scan.DPHI_MAX)))
    steps.append(("5-80 GeV (outermost sidebands)", steps[-1][1] & (c["mass"] > 5) & (c["mass"] < 80)))
    for name, keep in steps:
        print(f"{name}: {keep.sum()} ({(keep & c['os']).sum()} opposite-sign, {(keep & ~c['os']).sum()} same-sign)")
    keep = steps[-1][1]
    for k in ("hlt0", "hlt1"):
        print(f"  {k} fired: {(keep & c[k]).sum()}")
    eta = np.abs(np.r_[c["mu0_eta"][keep], c["mu1_eta"][keep]])
    print(f"  |eta| max {eta.max():.2f}; isolation median {np.median(c['mu0_pfRelIso04_all'][keep]):.2f}")
    back = steps[2][1] & (dphi > 3.0) & (np.abs(c["mu0_eta"] + c["mu1_eta"]) < 0.1)
    print(f"  removed by the dphi cut and back-to-back with eta0 ~ -eta1 (cosmic-like): {back.sum()}")
    for a, b in ((17, 8), (23, 23)):
        floor = np.sqrt(2 * a * b * (1 - np.cos(scan.DPHI_MAX)))
        print(
            f"  lowest mass of a pair at pT {a} and {b} GeV with |dphi| >= {scan.DPHI_MAX}, so the cut removes pairs only above it: {floor:.1f} GeV"
        )
    edges = 5 * (1 + cathode.BIN_REL) ** np.arange(int(np.log(16) / np.log(1 + cathode.BIN_REL)) + 1)
    OUT.mkdir(exist_ok=True)
    with (OUT / "spectrum.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["lo", "hi", "os", "ss"])
        hs = [np.histogram(c["mass"][keep & (c["os"] == s)], edges)[0] for s in (True, False)]
        w.writerows([[round(a, 3), round(b, 3), o, s] for a, b, o, s in zip(edges[:-1], edges[1:], *hs, strict=True)])


def spurious() -> None:
    """Print each window's uncut SR count against the quintic sideband fit, and the pull, for both charge samples."""
    for os_ in (True, False):
        m, _ = scan.load(os_)
        pulls = []
        for k, (sbl, sr, sbh) in enumerate(scan.windows()):
            cathode.set_windows(sbl, sr=sr, sbh=sbh)
            n = int(((m > sr[0]) & (m < sr[1])).sum())
            b, s = cathode._sr_bkg(m[(m > sbl[0]) & (m < sbh[1])])
            pull = (n - b) / np.sqrt(b + s**2)
            pulls.append(pull)
            print(f"{'OS' if os_ else 'SS'} window {k:2d} SR {sr[0]:.2f}-{sr[1]:.2f}: {n} vs {b:.1f} +- {s:.1f}, "
                  f"pull {pull:+.2f}, spurious {n - b:+.1f} ({(n - b) / s if s else 0:+.2f} fit sd)")  # fmt: skip
        p = np.array(pulls[2:])
        print(f"{'OS' if os_ else 'SS'} non-Upsilon windows: mean pull {p.mean():+.2f}, sd {p.std():.2f}, "
              f"max |pull| {np.abs(p).max():.2f}")  # fmt: skip


def corr() -> None:
    """Print the Spearman correlation of log dimuon pT with mass in each window's sidebands."""
    for os_ in (True, False):
        m, x = scan.load(os_)
        for k, (sbl, sr, sbh) in enumerate(scan.windows()):
            sb = ((m > sbl[0]) & (m < sr[0])) | ((m > sr[1]) & (m < sbh[1]))
            rho, _ = spearmanr(m[sb], x[sb, 0])
            print(f"{'OS' if os_ else 'SS'} window {k:2d} SR {sr[0]:.2f}-{sr[1]:.2f}: {sb.sum()} SB events, "
                  f"Spearman(mass, log pT) {rho:+.2f}")  # fmt: skip


def _inject(m: np.ndarray, *, x: np.ndarray, mass: float, dxy: tuple[float, float], n: int, seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    ms = rng.normal(mass, scan.SIG_WIDTH * mass, n)
    pt = np.log(scan.SIG_PT) + 0.3 * rng.standard_normal(n)
    sig = rng.uniform(np.log(dxy[0]), np.log(dxy[1]), size=(n, 2))
    iso = x[rng.integers(len(x), size=n)][:, 3:]
    return np.r_[m, ms], np.r_[x, np.column_stack([pt, sig, iso])]


def _decay(rng: np.random.Generator, *, mass: np.ndarray, log_pt: np.ndarray) -> np.ndarray:
    n = len(mass)
    pt, eta, phi = np.exp(log_pt), rng.uniform(-PARENT_ETA, PARENT_ETA, n), rng.uniform(-np.pi, np.pi, n)
    p4 = np.stack([np.sqrt(mass**2 + (pt * np.cosh(eta)) ** 2), pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)])
    cos_t, ph = rng.uniform(-1, 1, n), rng.uniform(-np.pi, np.pi, n)
    sin_t, q = np.sqrt(1 - cos_t**2), mass / 2
    k = np.stack([q * sin_t * np.cos(ph), q * sin_t * np.sin(ph), q * cos_t])
    beta = p4[1:] / p4[0]
    b2 = (beta**2).sum(axis=0)
    gamma = 1 / np.sqrt(1 - b2)
    mus = []
    for sign in (1, -1):
        kk = sign * k
        bk = (beta * kk).sum(axis=0)
        mom = kk + ((gamma - 1) * bk / b2 + gamma * q) * beta
        mus.append(
            (np.hypot(mom[0], mom[1]), np.arcsinh(mom[2] / np.hypot(mom[0], mom[1])), np.arctan2(mom[1], mom[0]))
        )
    (pt1, eta1, phi1), (pt2, eta2, phi2) = mus
    dphi = np.abs((phi1 - phi2 + np.pi) % (2 * np.pi) - np.pi)
    lead, sub = np.maximum(pt1, pt2), np.minimum(pt1, pt2)
    return (lead > scan.CUTS["mu0_pt"]) & (sub > scan.CUTS["mu1_pt"]) & (dphi < scan.DPHI_MAX) & (
        np.abs(eta1) < 2.4) & (np.abs(eta2) < 2.4)  # fmt: skip


def _kin_inject(m: np.ndarray, x: np.ndarray, mass: float, dxy: tuple[float, float], n: int, seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    draw = 20 * n
    ms = rng.normal(mass, scan.SIG_WIDTH * mass, draw)
    pt = np.log(scan.SIG_PT) + 0.3 * rng.standard_normal(draw)
    ok = _decay(rng, mass=ms, log_pt=pt)
    ms, pt = ms[ok][:n], pt[ok][:n]
    sig = rng.uniform(np.log(dxy[0]), np.log(dxy[1]), size=(n, 2))
    iso = x[rng.integers(len(x), size=n)][:, 3:]
    return np.r_[m, ms], np.r_[x, np.column_stack([pt, sig, iso])], float(ok.mean())


def kin() -> None:
    """Redo the reach grid with each injected parent decayed and kept only if its muons pass every cut, in one pool."""
    ws = scan.windows()
    trials = len(ws) * sum(f < 1 for f in cathode.FPRS)
    base = {os_: scan.load(os_) for os_ in (False, True)}
    jobs = []
    for mass in sorted({k[0] for k in REACH}):
        holding = [k for k, w in enumerate(ws) if w[1][0] < mass < w[1][1]]
        for lo in (5, 20):
            for os_, sizes in ((False, KIN_SIZES), (True, KIN_OS_SIZES)):
                for n in sizes:
                    m, x, acc = _kin_inject(*base[os_], mass, (lo, 20 if lo == 5 else 200), n, scan.SEED)
                    jobs += [((os_, mass, lo, n, acc), (k, m, x)) for k in holding]
    best: dict[tuple, float] = {}
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for key, (_, _, _, rows) in zip(
            (j[0] for j in jobs), pool.map(scan._window, [j[1] for j in jobs]), strict=True
        ):
            p = min(1.0, trials * norm.sf(max(r[4] for r in rows if r[0] < 1)))
            best[key] = max(best.get(key, 0.0), float(norm.isf(p)) if p < 0.5 else 0.0)
    for (os_, mass, lo, n, acc), zg in sorted(best.items()):
        print(f"RESULT {'OS' if os_ else 'SS'} mass {mass} dxy>{lo} N {n}: acceptance {acc:.2f}, global Z {zg:.2f} "
              f"{'found' if zg >= scan.LINE else 'missed'}")  # fmt: skip


def inject() -> None:
    """Inject each cell's reach-size signal into opposite-sign pairs (os) or same-sign pairs under two new seeds."""
    os_ = sys.argv[2] == "os"
    m0, x0 = scan.load(os_)
    ws = scan.windows()
    trials = len(ws) * sum(f < 1 for f in cathode.FPRS)
    jobs = []
    for (mass, lo), n in REACH.items():
        for seed in (0,) if os_ else SEEDS:
            m, x = _inject(m0, x=x0, mass=mass, dxy=(lo, 20 if lo == 5 else 200), n=n, seed=scan.SEED + seed)
            jobs += [((mass, lo, n, seed), (k, m, x)) for k, w in enumerate(ws) if w[1][0] < mass < w[1][1]]
    best: dict[tuple, float] = {}
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
        for key, (k, _, _, rows) in zip(
            (j[0] for j in jobs), pool.map(scan._window, [j[1] for j in jobs]), strict=True
        ):
            fpr, obs, b, s, z = max((r for r in rows if r[0] < 1), key=lambda r: r[4])
            p = min(1.0, trials * norm.sf(z))
            zg = float(norm.isf(p)) if p < 0.5 else 0.0
            best[key] = max(best.get(key, 0.0), zg)
            print(f"{'OS' if os_ else 'SS'} mass {key[0]} dxy>{key[1]} N {key[2]} seed +{key[3]} window {k}: "
                  f"FPR {fpr:.3f} {obs} vs {b:.1f} +- {s:.1f}, local Z {z:.2f}, global Z {zg:.2f}",
                  flush=True)  # fmt: skip
    for key, zg in sorted(best.items()):
        print(f"RESULT {'OS' if os_ else 'SS'} mass {key[0]} dxy>{key[1]} N {key[2]} seed +{key[3]}: global Z "
              f"{zg:.2f} {'found' if zg >= scan.LINE else 'missed'}")  # fmt: skip


def rescale() -> None:
    """Recompute each opposite-sign window's best local Z with sigma_fit times the pulls' standard deviation."""
    line = re.compile(r"window +\d+ SR ([\d.]+)-([\d.]+) GeV: .*: (\d+) vs ([\d.]+) \+- ([\d.]+), local Z")
    with open("out/scan2_os.log") as fh:
        rows = [m.groups() for ln in fh if (m := line.search(ln)) and "Upsilon" not in ln]
    for lo, hi, n, b, s in rows:
        z, z_small = (
            cathode._z(n=float(n), b=float(b), s=float(s)),
            cathode._z(n=float(n), b=float(b), s=PULL_SD * float(s)),
        )
        print(f"OS SR {lo}-{hi} GeV: {n} vs {b} +- {s}: local Z {z:.2f}, with sigma x {PULL_SD} {z_small:.2f}")
    trials = 140  # out/scan2_os.log's trial count: 20 windows times 7 cuts
    print(f"local Z a global {scan.LINE} sigma needs over {trials} trials: {norm.isf(norm.sf(scan.LINE) / trials):.2f}")


if __name__ == "__main__":
    {"rescale": rescale, "yields": yields, "spurious": spurious, "corr": corr, "inject": inject, "kin": kin}[
        sys.argv[1]
    ]()
