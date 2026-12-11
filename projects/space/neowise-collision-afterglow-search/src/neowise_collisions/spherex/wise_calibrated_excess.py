"""The calibrated SPHEREx check fixed in probe.md on 2026-11-14 before it is run: put the star's 2025-26 SPHEREx light
at 4.2-5.0 um on the WISE W2 scale through its comparison stars' CatWISE W2, and call its side of the 2018 step.
Usage: wise_calibrated_excess.py VET_DIR SPHEREX_TSV SOURCE_ID   (prints the levels, the implied W2 and the call)"""

import csv
import io
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import httpx
from probe_common.containers import members

from neowise_collisions.vetting.light_curve_review import _query, ok, visits
from neowise_collisions.vetting.single_candidate_vetting import _irsa

FADE = (57839.5, 57841.2)  # the 2017-03 visit, left out of both levels
STEP = 58150.0  # MJD between the last pre-step visit (2017-09) and the first post-step one (2018-03)
BANDS = {"W1": (3.0, 3.8), "W2": (4.2, 5.0)}  # micron of SPHEREx light standing in for each WISE band
MATCH_AS, SIG = 2.5, 3.0


def _mad_err(v: list[float]) -> float:
    m = st.median(v)
    return 1.4826 * st.median(abs(x - m) for x in v) / len(v) ** 0.5


def _levels(vet: Path, *, sid: str) -> dict[str, tuple[float, float]]:
    rows = [r for _, blob in members(vet / "flagged_irsa", "flagged_*.csv")
            for r in csv.DictReader(io.StringIO(blob.decode())) if r["sid"] == sid and ok(r)]  # fmt: skip
    V = [v for v in visits(rows) if not FADE[0] <= v[0] <= FADE[1]]
    out = {}
    for name, b in (("W1", 1), ("W2", 2)):
        pre, post = [v[b] for v in V if v[0] < STEP], [v[b] for v in V if v[0] >= STEP]
        out[name] = (st.median(pre), st.median(post))
        print(f"NEOWISE {name}: before the step {out[name][0]:.3f} ({len(pre)} visits), after {out[name][1]:.3f} "
              f"({len(post)} visits)")  # fmt: skip
    return out


def _catwise(client: httpx.Client, *, sid: str) -> dict[str, float]:
    g = _query(f"SELECT ra, dec FROM gaiadr3.gaia_source WHERE source_id = {sid}")[0]
    ra, dec = float(g["ra"]), float(g["dec"])
    cone = f"CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {MATCH_AS / 3600}))=1"
    best: dict[str, float] = {}
    sep = math.inf
    for r in _irsa(client, q=f"SELECT ra, dec, w1mpro, w2mpro FROM catwise_2020 WHERE {cone}"):
        d = math.hypot((float(r["ra"]) - ra) * math.cos(math.radians(dec)), float(r["dec"]) - dec)
        if r["w1mpro"] and r["w2mpro"] and d < sep:
            sep, best = d, {"W1": float(r["w1mpro"]), "W2": float(r["w2mpro"])}
    return best


def main() -> None:
    """Print the star's SPHEREx light on the WISE scale and call its side of the 2018 step."""
    vet, tsv, sid = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    levels = _levels(vet, sid=sid)
    rows = list(csv.DictReader(tsv.open(), delimiter="\t"))
    with httpx.Client(timeout=300) as client:
        cat = {c: _catwise(client, sid=c) for c in sorted({r["sid"] for r in rows} - {sid})}
    cat = {c: m for c, m in cat.items() if m}
    print(f"Comparison stars with CatWISE photometry: {len(cat)}")
    for name, (lo, hi) in BANDS.items():
        by_img: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            if lo <= float(r["lam"]) < hi:
                by_img[r["uri"]].append(r)
        per_img, per_comp = [], defaultdict(list)
        for rs in by_img.values():
            t = [float(r["flux"]) for r in rs if r["sid"] == sid]
            if not t or t[0] <= 0:
                continue
            m = {r["sid"]: cat[r["sid"]][name] - 2.5 * math.log10(t[0] / float(r["flux"]))
                 for r in rs if r["sid"] in cat and float(r["flux"]) > 0}  # fmt: skip
            if len(m) >= 3:
                per_img.append(st.median(m.values()))
                for c, v in m.items():
                    per_comp[c].append(v)
        comp = [st.median(v) for v in per_comp.values()]
        mag = st.median(per_img)
        err = math.hypot(_mad_err(per_img), _mad_err(comp))
        pre, post = levels[name]
        mid = (pre + post) / 2
        call = ("post-step" if mag < mid and mag < pre - SIG * err
                else "pre-step" if mag > mid and mag > post + SIG * err else "undecided")  # fmt: skip
        print(f"SPHEREx {lo}-{hi} um as {name}: {mag:.3f} ± {err:.3f} ({len(per_img)} images, {len(comp)} comparisons;"
              f" per-comparison {min(comp):.2f} to {max(comp):.2f}); {call}")  # fmt: skip


if __name__ == "__main__":
    main()
