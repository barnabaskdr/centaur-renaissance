"""Post-hoc checks the 2026-11-29 cold read of note.md asked for, none preregistered: power prints exact intervals for
every reported rate and the chance a good detector passes the frozen rule at these sample sizes; nulls prints how
quiet-window levels vary with disk position and date, and the flare-against-own-null sign tests, from the saved scores.
Usage: referee_checks.py power|nulls (from the probe folder)"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom, binomtest, spearmanr

from sunquake_census.heldout.detector_retune import score

H1 = Path("out/h1")
RATES = [("time-distance stack, flares", 1, 21), ("time-distance stack, nulls", 1, 20),
         ("strong held-out, flares", 2, 7), ("strong held-out, nulls", 0, 8),
         ("weak held-out, flares", 9, 12), ("weak held-out, nulls", 5, 13),
         ("per-event rule, in sample", 13, 24), ("fixed 95th-percentile null, in sample", 17, 31)]  # fmt: skip
TESTS = [("strong held-out", 7, 8), ("weak held-out", 12, 13)]  # scored flares, scored nulls
GOOD = [(0.9, 0.02), (0.9, 0.05), (0.95, 0.01)]  # hypothetical true recovery and false-alarm rates


def _cp(k: int, *, n: int) -> tuple[float, float]:
    lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def power() -> None:
    """Print Clopper-Pearson intervals and the frozen rule's pass probability for good detectors."""
    for name, k, n in RATES:
        lo, hi = _cp(k=k, n=n)
        print(f"{name}: {k} of {n} = {k / n:.0%} (95% {lo:.0%}-{hi:.0%})")
    for name, nf, nn in TESTS:
        need, fa_max = int(np.ceil(0.8 * nf)), (0 if nn < 20 else int(np.ceil(0.05 * nn)) - 1)
        for r, f in GOOD:
            p = binom.sf(need - 1, nf, r) * binom.cdf(fa_max, nn, f)
            print(f"{name} ({nf} flares, {nn} nulls; needs {need} detections and at most {fa_max} false alarms): "
                  f"recovery {r:.0%}, false alarms {f:.0%}: passes with probability {p:.2f}")  # fmt: skip


def _rows() -> list[dict]:
    out = []
    for run in ("ref", "weak"):
        maps = {m.stem.split("_", 1)[1]: m for m in (H1 / run / "maps").glob("*.npz")}
        for ln in (H1 / run / "blind.jsonl").read_text().splitlines():
            r = json.loads(ln)
            for kind in ("flare", "null"):
                w = r.get(kind, {})
                key = w.get("onset", "").replace(":", "")
                if w.get("status") == "scored" and key in maps:
                    d = np.load(maps[key])
                    v = score(d["5-7"].astype(np.float32), int(d["pre"]), int(d["i_fl"]), None, (-5, 30), "top")
                    out.append({"run": run, "id": r["id"], "kind": kind, "value": v, "onset": w["onset"],
                                "dist": float(np.hypot(*w["site_hpc"]))})  # fmt: skip
    return out


def nulls() -> None:
    """Print quiet-window level against disk distance and year, and the flare-over-own-null sign tests."""
    rows = _rows()
    nul = [r for r in rows if r["kind"] == "null"]
    val = np.array([n["value"] for n in nul])
    dist = np.array([n["dist"] for n in nul])
    year = np.array([int(n["onset"][:4]) for n in nul])
    print(f"scored nulls {len(nul)} (detector_retune.py's picked statistic): median {np.median(val):.2f}, "
          f"range {val.min():.2f}-{val.max():.2f}")  # fmt: skip
    for name, x in (("distance from disk centre", dist), ("year", year)):
        rho, p = spearmanr(x, val)
        print(f"  Spearman with {name}: {rho:+.2f} (p {p:.2f})")
    for lo, hi in ((0, 400), (400, 600), (600, 800)):
        sel = (dist >= lo) & (dist < hi)
        if sel.any():
            print(f"  {lo}-{hi} arcsec: {sel.sum()} nulls, median {np.median(val[sel]):.2f}, max {val[sel].max():.2f}")
    for y in sorted(set(year)):
        print(f"  {y}: {(year == y).sum()} nulls, median {np.median(val[year == y]):.2f}")
    for run in ("ref", "weak"):
        f = {r["id"]: r["value"] for r in rows if r["run"] == run and r["kind"] == "flare"}
        n = {r["id"]: r["value"] for r in rows if r["run"] == run and r["kind"] == "null"}
        pairs = [(f[i], n[i]) for i in f.keys() & n.keys()]
        k = sum(a > b for a, b in pairs)
        print(f"{run}: flare above its own null in {k} of {len(pairs)} pairs, "
              f"sign test p {binomtest(k, len(pairs)).pvalue:.4f}")  # fmt: skip


if __name__ == "__main__":
    {"power": power, "nulls": nulls}[sys.argv[1]]()
