"""Confirmation test of the 2016G jet-pair candidate in window 10 (SR 20.40-24.02 GeV) on 2016H, with the frozen
choice of features and the Upsilon mask: `os` scans every window of the 2016H opposite-sign pairs, `ss` the same-sign
control; window 10 confirms when its best local Z, corrected for the FPR rungs tried, reaches LINE."""

import json
import sys

from scipy.stats import norm

from muon_pair_anomaly.search import cathode
from muon_pair_anomaly.search import displaced_scan as scan
from muon_pair_anomaly.search import jet_pair_scan as jet
from muon_pair_anomaly.search import upsilon_diagnosis as diag

CANDIDATE = 10  # the 2016G window that crossed the frozen candidate line
LINE = 3.0  # Z in window 10 after the FPR-rung trials factor; also the same-sign global-Z ceiling


def main() -> None:
    """Scan 2016H in the given sign mode and print each window's Z and the verdict on window 10."""
    mode = sys.argv[1]
    d = json.loads((diag.OUT / "choice.json").read_text())
    m, x = jet.load(os_=mode == "os", period="H")
    x = x[:, : d["features"]]
    print(f"{mode} 2016H, {d['features']} features, mask {d['mask']}: {len(m)} events after the cuts", flush=True)
    ws = scan.windows()
    rungs = sum(f < 1 for f in cathode.FPRS)
    trials = len(ws) * rungs
    res = diag._scan([(mode, k, m, x, True) for k in range(len(ws))], log=diag.OUT / f"confirm_{mode}_2016H.jsonl")
    worst = (0.0, -1)
    for (_, k), rows in sorted(res.items()):
        fpr, n, b, s, z = diag._best(rows)
        zg = float(norm.isf(min(0.5, trials * norm.sf(z))))
        zc = float(norm.isf(min(0.5, rungs * norm.sf(z))))
        if k not in diag.UPSILON and zg > worst[0]:
            worst = (zg, k)
        sr = ws[k][1]
        print(
            f"window {k:2d} SR {sr[0]:.2f}-{sr[1]:.2f} GeV: best at FPR {fpr:.3f}: {n} vs {b:.1f} +- {s:.1f}, "
            f"local Z {z:.2f}, rung-corrected Z {zc:.2f}, global Z {zg:.2f}"
        )
        if k == CANDIDATE:
            for r in rows:
                print(f"  window {k} FPR {r[0]:.3f}: {r[1]} vs {r[2]:.1f} +- {r[3]:.1f}, Z {r[4]:.2f}")
            if mode == "os":
                print(f"os verdict: window {k} {'CONFIRMS' if zc >= LINE else 'does not confirm'} (Z {zc:.2f})")
    print(f"{mode}: best global Z outside the Upsilon windows {worst[0]:.2f} in window {worst[1]} over {trials} trials")


if __name__ == "__main__":
    main() if len(sys.argv) == 2 and sys.argv[1] in ("ss", "os") else sys.exit("usage: confirm_2016h.py ss|os")
