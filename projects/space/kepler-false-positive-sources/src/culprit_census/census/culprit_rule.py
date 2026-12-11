"""Apply the culprit rule to folded KOIs: a neighbour whose eclipse reaches SNR 7, is over twice the host's depth
and beats the host's SNR is the culprit; print each KOI's class and the tally per class.
Arguments: FOLDS_JSON"""

import json
import sys

import numpy as np

with open(sys.argv[1]) as fh:
    res = json.load(fh)
SNR = 7.0
tally = {}
for r in res:
    s = [x for x in r["srcs"] if "depth" in x]
    host = next((x for x in s if x["dist"] == 0), None)
    nbs = [x for x in s if x["dist"] > 0]
    miss = sum(1 for x in r["srcs"] if x.get("missing"))
    hs = host["snr"] if host else np.nan
    hd = host["depth"] if host else np.nan
    best = max(nbs, key=lambda x: x["snr"], default=None)
    if best and best["snr"] >= SNR and best["depth"] > 2 * max(hd, 0) and (not host or best["snr"] > hs):
        cls = "neighbour"
        hf = host["flux"] if host else np.nan
        exp = r["koi_depth"] * hf / best["flux"] if host and best["flux"] > 0 else np.nan
        note = f'nb {best["fname"]} d={best["dist"]:.1f}" depth={best["depth"]:.0f} snr={best["snr"]:.1f} exp_from_dilution={exp:.0f} sec={best["sec"]:.0f}'
    elif host and hs >= SNR:
        cls = "host"
        note = f"host depth={hd:.0f} snr={hs:.1f} koi_depth={r['koi_depth']:.0f}" + (
            f"; best nb snr={best['snr']:.1f} depth={best['depth']:.0f} d={best['dist']:.1f}" if best else ""
        )
    else:
        cls = "none"
        note = f"host snr={hs:.1f}" + (f"; best nb snr={best['snr']:.1f}" if best else "")
    tally.setdefault(r["set"], {}).setdefault(cls, 0)
    tally[r["set"]][cls] += 1
    print(f"{r['set']:9s} {r['koi']:10s} P={r['P']:8.3f} n_src={len(r['srcs'])} miss={miss} -> {cls:9s} {note}")
print(tally)
