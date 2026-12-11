"""Non-isolated muon pairs plus a jet: our CATHODE (search.cathode) slid over the displaced scan's 20 signal regions
(9-50 GeV) on data/skim_jet_2016{H,G}/. Arguments: ss|inject|os [G], the same-sign control, the same-sign sample with
a signal injected, or the opposite-sign target, on 2016H or with G on 2016G; frozen in probe.md before os runs."""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import norm

from muon_pair_anomaly.search import cathode
from muon_pair_anomaly.search import displaced_scan as scan

CUTS = {"mu0_pt": 17.0, "mu1_pt": 8.0, "mu0_pfRelIso04_all": 0.55, "mu1_pfRelIso04_all": 0.55}  # lower bounds
BTAG_M = 0.2489  # DeepJet medium working point, UL2016 post-VFP
# The injected resonance: events, mass (GeV), relative width, dimuon pT (GeV); its jet is b-tagged.
SIG_N, SIG_MASS, SIG_WIDTH, SIG_PT = 300, 25.0, 0.015, 25.0
SEED = 20261209
WORKERS = 6  # each loads torch (~0.5 GB); ten workers' 5.2 GB tree tripped memguard's 4 GB kill under load


def _features(c: dict[str, np.ndarray]) -> np.ndarray:
    ip = [np.log(np.clip(c[f"mu{i}_ip3d"], 1e-6, None)) for i in (0, 1)]  # cm
    return np.stack([np.log(c["dimu_pt"]), *ip, np.log(c["jet0_pt"]), c["jet0_btagDeepFlavB"]], axis=1)


def load(*, os_: bool, period: str) -> tuple[np.ndarray, np.ndarray]:
    """Mass and features (log dimuon pT, log IP3D of each muon, log jet pT, jet b-tag score) after the cuts."""
    c = {k: np.asarray(v) for k, v in pq.read_table(f"dl/data/skim_jet_2016{period}").to_pydict().items()}
    dphi = np.abs((c["mu0_phi"] - c["mu1_phi"] + np.pi) % (2 * np.pi) - np.pi)
    keep = c["trigger"] & (c["os"] == os_) & (dphi < scan.DPHI_MAX)
    for k, lo in CUTS.items():
        keep &= c[k] > lo
    return c["mass"][keep], _features(c)[keep]


def inject(m: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Add SIG_N narrow-resonance events whose IP3D and jet pT come from random data events, b-tag from tagged ones."""
    rng = np.random.default_rng(SEED)
    ms = rng.normal(SIG_MASS, SIG_WIDTH * SIG_MASS, SIG_N)
    pt = np.log(SIG_PT) + 0.3 * rng.standard_normal(SIG_N)
    rest = x[rng.integers(len(x), size=SIG_N)][:, 1:4]
    tagged = x[x[:, 4] > BTAG_M][:, 4]
    btag = tagged[rng.integers(len(tagged), size=SIG_N)]
    return np.r_[m, ms], np.r_[x, np.column_stack([pt, rest, btag])]


def main() -> None:
    """Scan every window in parallel, log each window's rows to out/jet_scan/, and print the frozen verdict."""
    mode = sys.argv[1]
    period = sys.argv[2] if len(sys.argv) == 3 else "H"
    m, x = load(os_=mode == "os", period=period)
    if mode == "inject":
        m, x = inject(m, x)
    print(f"{mode} 2016{period}: {len(m)} events after the cuts", flush=True)
    ws = scan.windows()
    trials = len(ws) * sum(f < 1 for f in cathode.FPRS)
    out = Path("out/jet_scan")
    out.mkdir(parents=True, exist_ok=True)
    best = (0.0, -1)
    with (
        ProcessPoolExecutor(min(WORKERS, (os.cpu_count() or 2) - 2)) as pool,
        (out / f"{mode}_2016{period}.jsonl").open("w") as f,
    ):
        for k, n_sb, n_sr, rows in pool.map(scan._window, [(k, m, x) for k in range(len(ws))]):
            f.write(json.dumps({"window": k, "n_sb": n_sb, "n_sr": n_sr, "rows": rows}) + "\n")
            fpr, n, b, s, z = max((r for r in rows if r[0] < 1), key=lambda r: r[4])
            p_global = min(1.0, trials * norm.sf(z))
            z_global = float(norm.isf(p_global)) if p_global < 0.5 else 0.0
            sr = ws[k][1]
            known = sr[0] < scan.KNOWN[1] and sr[1] > scan.KNOWN[0]
            if not known and z_global > best[0]:
                best = (z_global, k)
            print(
                f"window {k:2d} SR {sr[0]:.2f}-{sr[1]:.2f} GeV: {n_sb} SB, {n_sr} SR; best at FPR {fpr:.3f}: {n} vs "
                f"{b:.1f} +- {s:.1f}, local Z {z:.2f}, global Z {z_global:.2f}{' (Upsilon window)' if known else ''}",
                flush=True,
            )
    print(f"{mode}: best global Z outside the Upsilon windows {best[0]:.2f} in window {best[1]} over {trials} trials")


if __name__ == "__main__":
    ok = len(sys.argv) in (2, 3) and sys.argv[1] in ("ss", "inject", "os") and sys.argv[2:] in ([], ["G"])
    main() if ok else sys.exit("usage: jet_pair_scan.py ss|inject|os [G]")
