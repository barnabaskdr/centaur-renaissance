"""Why the jet-pair scan's Upsilon control failed, then the refrozen jet-pair scan on 2016G. `diagnose` reruns
the Upsilon windows on read 2016H opposite-sign pairs, undoing the jet-pair changes from the reproduction one at a time,
and the masked windows 1-9, then writes the frozen choice of features; `ss|inject|os` scan 2016G with that choice."""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.stats import norm

from muon_pair_anomaly.search import cathode
from muon_pair_anomaly.search import displaced_scan as scan
from muon_pair_anomaly.search import jet_pair_scan as jet

MASK = (9.2, 10.6)  # GeV, Upsilon(1S) to (3S) at about two mass resolutions either side
UPSILON = (0, 1)  # the windows whose signal region holds an Upsilon state
MASKED = range(1, 10)  # windows whose sidebands reach into MASK
LINE = 3.0  # local Z in window 0 the no-jet-features run must reach to replace the five frozen features
OUT = Path("out/upsilon_diag")


def _window(args: tuple[int, np.ndarray, np.ndarray, bool]) -> tuple[int, int, int, list]:
    k, m, x, masked = args
    torch.set_num_threads(1)
    sbl, sr, sbh = scan.windows()[k]
    cathode.set_windows(sbl, sr=sr, sbh=sbh, mask=MASK if masked else None)
    inside = (m > sbl[0]) & (m < sbh[1])
    return (k, *cathode.run(m[inside], x[inside]))


def _no_jet_2016h() -> tuple[np.ndarray, np.ndarray]:
    t = pq.read_table(
        "dl/data/skim_2016H",
        filters=[("os", "=", True), ("trigger", "=", True), ("mass", ">", 5.0), ("mass", "<", 17.5)],
    )
    c = {k: np.asarray(v) for k, v in t.to_pydict().items()}
    dphi = np.abs((c["mu0_phi"] - c["mu1_phi"] + np.pi) % (2 * np.pi) - np.pi)
    keep = dphi < scan.DPHI_MAX
    for k, lo in jet.CUTS.items():
        keep &= c[k] > lo
    ip = [np.log(np.clip(c[f"mu{i}_ip3d"], 1e-6, None)) for i in (0, 1)]  # cm
    return c["mass"][keep], np.stack([np.log(c["dimu_pt"]), *ip], axis=1)[keep]


def _best(rows: list) -> tuple[float, int, float, float, float]:
    return max((r for r in rows if r[0] < 1), key=lambda r: r[4])


def _scan(jobs: list[tuple[str, int, np.ndarray, np.ndarray, bool]], *, log: Path) -> dict[tuple[str, int], list]:
    workers = min(jet.WORKERS, len(jobs), (os.cpu_count() or 2) - 2)
    with ProcessPoolExecutor(workers) as pool, log.open("w") as f:
        res = list(pool.map(_window, [(k, m, x, masked) for _, k, m, x, masked in jobs]))
        out = {}
        for (arm, *_), (k, n_sb, n_sr, rows) in zip(jobs, res, strict=True):
            f.write(json.dumps({"arm": arm, "window": k, "n_sb": n_sb, "n_sr": n_sr, "rows": rows}) + "\n")
            out[arm, k] = rows
    return out


def diagnose() -> None:
    """Upsilon windows with the Delta-phi cut alone, plus the jet, plus its features; masked windows 1-9; the choice."""
    m5, x5 = jet.load(os_=True, period="H")
    m0, x0 = _no_jet_2016h()
    jobs = [("no jet, dphi", k, m0, x0, False) for k in UPSILON]
    jobs += [("jet, 3 features", k, m5, x5[:, :3], False) for k in UPSILON]
    jobs += [("jet, 5 features, masked", k, m5, x5, True) for k in MASKED]
    OUT.mkdir(parents=True, exist_ok=True)
    res = _scan(jobs, log=OUT / "diagnose_2016H.jsonl")
    for (arm, k), rows in res.items():
        fpr, n, b, _s, z = _best(rows)
        _, n1, b1, s1, _ = rows[0]
        print(
            f"{arm:24s} window {k}: FPR 1 {n1} vs {b1:.1f} +- {s1:.1f}; best at FPR {fpr:.3f} {n} vs {b:.1f}, Z {z:.2f}"
        )
    three = _best(res["jet, 3 features", 0])[4] >= LINE
    (OUT / "choice.json").write_text(json.dumps({"features": 3 if three else 5, "mask": MASK}))
    print(f"choice: {3 if three else 5} features, Upsilon masked from every sideband")


def main() -> None:
    """Scan 2016G with the frozen choice and print each window's best Z and the verdict against the line."""
    mode = sys.argv[1]
    if mode == "diagnose":
        diagnose()
        return
    d = json.loads((OUT / "choice.json").read_text())
    m, x = jet.load(os_=mode == "os", period="G")
    if mode == "inject":
        m, x = jet.inject(m, x)
    x = x[:, : d["features"]]
    print(f"{mode} 2016G, {d['features']} features, mask {d['mask']}: {len(m)} events after the cuts", flush=True)
    ws = scan.windows()
    trials = len(ws) * sum(f < 1 for f in cathode.FPRS)
    res = _scan([(mode, k, m, x, True) for k in range(len(ws))], log=OUT / f"{mode}_2016G.jsonl")
    best = (0.0, -1)
    for (_, k), rows in res.items():
        fpr, n, b, s, z = _best(rows)
        p_global = min(1.0, trials * norm.sf(z))
        z_global = float(norm.isf(p_global)) if p_global < 0.5 else 0.0
        if k not in UPSILON and z_global > best[0]:
            best = (z_global, k)
        sr = ws[k][1]
        tag = " (Upsilon window)" if k in UPSILON else ""
        print(
            f"window {k:2d} SR {sr[0]:.2f}-{sr[1]:.2f} GeV: best at FPR {fpr:.3f}: {n} vs {b:.1f} +- {s:.1f}, "
            f"local Z {z:.2f}, global Z {z_global:.2f}{tag}"
        )
    print(f"{mode}: best global Z outside the Upsilon windows {best[0]:.2f} in window {best[1]} over {trials} trials")


if __name__ == "__main__":
    ok = len(sys.argv) == 2 and sys.argv[1] in ("diagnose", "ss", "inject", "os")
    main() if ok else sys.exit("usage: upsilon_diagnosis.py diagnose|ss|inject|os")
