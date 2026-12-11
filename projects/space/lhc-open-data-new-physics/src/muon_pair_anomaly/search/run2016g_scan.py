"""Run the frozen displaced-pair scan once on the Run2016G skim, unchanged but for its input, and score it with the
2016H calibration frozen in probe.md: each local Z becomes max(0, Z - max(0, mu)) / max(1, c) before the Bonferroni
factor. Arguments: ss|os (scan one sign into out/run2016g/) | verdict (the frozen candidate and void calls)."""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import norm

from muon_pair_anomaly.search import calibrate, cathode
from muon_pair_anomaly.search import displaced_scan as scan

SKIM = Path("dl/data/skim_disp2_2016G")
OUT = Path("out/run2016g")


def _load(*, os_: bool) -> tuple[np.ndarray, np.ndarray]:
    c = {k: np.asarray(v) for k, v in pq.read_table(SKIM).to_pydict().items()}
    dphi = np.abs((c["mu0_phi"] - c["mu1_phi"] + np.pi) % (2 * np.pi) - np.pi)
    keep = (c["os"] == os_) & (dphi < scan.DPHI_MAX)
    for k, lo in scan.CUTS.items():
        keep &= c[k] > lo
    return c["mass"][keep], scan._features(c)[keep]


def _calibration() -> tuple[float, float]:
    pulls = []
    for p in sorted(calibrate.OUT.glob("null_*.jsonl")):
        for line in p.read_text().splitlines():
            w = json.loads(line)
            if not calibrate._known(w["window"]):
                pulls += [(n - b) / np.sqrt(b + s**2) for fpr, n, b, s, _z in w["rows"] if fpr < 1 and b > 0]
    return float(np.mean(pulls)), float(np.std(pulls))


def _scan(sign: str) -> None:
    m, x = _load(os_=sign == "os")
    OUT.mkdir(parents=True, exist_ok=True)
    todo = list(range(len(scan.windows())))
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool, (OUT / f"{sign}.jsonl").open("w") as f:
        for k, n_sb, n_sr, rows in pool.map(scan._window, [(k, m, x) for k in todo]):
            f.write(json.dumps({"window": k, "n_sb": n_sb, "n_sr": n_sr, "rows": rows}) + "\n")
            print(f"step: {sign} window {k}", flush=True)


def _verdict() -> None:
    mu, c = _calibration()
    trials = len(scan.windows()) * sum(f < 1 for f in cathode.FPRS)
    print(f"calibration: mean pull {mu:.3f}, std {c:.3f}; {trials} trials; line {scan.LINE}")
    best = {}
    for sign in ("ss", "os"):
        best[sign] = (0.0, -1)
        for line in (OUT / f"{sign}.jsonl").read_text().splitlines():
            w = json.loads(line)
            zc = max(max(0.0, r[4] - max(0.0, mu)) / max(1.0, c) for r in w["rows"] if r[0] < 1)
            pg = min(1.0, trials * norm.sf(zc))
            zg = float(norm.isf(pg)) if pg < 0.5 else 0.0
            sr = scan.windows()[w["window"]][1]
            known = calibrate._known(w["window"])
            print(
                f"{sign} window {w['window']:2d} SR {sr[0]:.2f}-{sr[1]:.2f} GeV: calibrated local Z {zc:.2f}, "
                f"global Z {zg:.2f}{' (Upsilon window)' if known else ''}"
            )
            if not known and zg > best[sign][0]:
                best[sign] = (zg, w["window"])
    void = best["ss"][0] >= scan.LINE
    print(f"same-sign control: best calibrated global Z {best['ss'][0]:.2f}: {'VOID' if void else 'clean'}")
    hit = best["os"][0] >= scan.LINE
    call = "VOID (control failed)" if void else ("CANDIDATE" if hit else "NO CANDIDATE")
    print(f"opposite-sign target: best calibrated global Z {best['os'][0]:.2f} in window {best['os'][1]}: {call}")


def main() -> None:
    """Scan one sign of the 2016G skim, or score both scans against the frozen line."""
    return _verdict() if sys.argv[1] == "verdict" else _scan(sys.argv[1])


if __name__ == "__main__":
    main() if len(sys.argv) == 2 and sys.argv[1] in ("ss", "os", "verdict") else sys.exit(
        "usage: run2016g_scan.py ss|os|verdict"
    )
