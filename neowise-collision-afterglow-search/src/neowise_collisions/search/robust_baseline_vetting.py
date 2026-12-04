"""Vet the full G < 14 run as fixed in probe.md on 2026-10-30: an outlier-robust baseline and a hot-star cut.

inject OUT_DIR: share of recovered injections (injection_recovery.py's seed and plateaus) the robust baseline keeps.
flags RAW_DIR AP_CSV: apply both steps to a run's dmag-0.2 flags from their raw rows and Gaia DR3 parameters."""

import ast
import csv
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

DMAG = 0.2
TEFF_MAX = 7500  # K; hotter flags are rejected, a missing Teff is kept
SEED, PLATEAU_DAYS, DW2, DW1, DRAWS_PER_STAR = 20261030, 730, -0.5, -0.25, 3  # as in injection_recovery.py

_src = Path(__file__).with_name("false_positive_run.py").read_text()
_keep: list[ast.stmt] = [
    n
    for n in ast.parse(_src).body
    if isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom))
    or (isinstance(n, ast.Assign) and ast.unparse(n.targets[0]).isupper())
]
_ns: dict = {}
exec(compile(ast.Module(body=_keep, type_ignores=[]), "false_positive_run.py", "exec"), _ns)
ok, visits, flag = _ns["ok"], _ns["visits"], _ns["flag"]


def robust(V: list[tuple[float, float, float, int]], *, dmag: float) -> bool | None:
    """Flag with the baseline set by the faintest half of visits (at least 3) instead of the faintest three."""
    if len(V) < 8:
        return None
    base = sorted(V, key=lambda v: -v[2])[: max(3, len(V) // 2)]
    b2 = st.median(v[2] for v in base)
    bc = st.median(v[1] - v[2] for v in base)
    run = best = 0
    for v in V:
        run = run + 1 if b2 - v[2] >= dmag and (v[1] - v[2]) - bc >= 0.1 else 0
        best = max(best, run)
    return best >= 2


def _inject(v: list[tuple[float, float, float, int]], *, start: float) -> list[tuple[float, float, float, int]]:
    return [(m, w1 + DW1, w2 + DW2, n) if start <= m < start + PLATEAU_DAYS else (m, w1, w2, n) for m, w1, w2, n in v]


def _by_star(files: list[Path]) -> dict[str, list[dict[str, str]]]:
    by = defaultdict(list)
    for f in files:
        for r in csv.DictReader(open(f)):
            if ok(r):
                by[r["sid"]].append(r)
    return by


def main() -> None:
    """Report the robust baseline's kept injections or vet a run's flags."""
    if sys.argv[1] == "inject":
        by = _by_star(sorted(Path(sys.argv[2]).glob("r*.csv")))
        rng = random.Random(SEED)
        rec = kept = 0
        for sid in sorted(by):
            v = visits(by[sid])
            if flag(v, DMAG) is not True and flag(v, DMAG) is not None:
                for _ in range(DRAWS_PER_STAR):
                    start = rng.uniform(v[0][0] - PLATEAU_DAYS / 2, v[-1][0] - PLATEAU_DAYS / 2)
                    vi = _inject(v, start=start)
                    if flag(vi, DMAG):
                        rec += 1
                        kept += bool(robust(vi, dmag=DMAG))
        print(f"recovered injections {rec}; kept by the robust baseline {kept} ({kept / rec:.1%})")
        return
    by = _by_star(sorted(Path(sys.argv[2]).glob("flagged_*.csv")))
    ap = {r["source_id"]: r for r in csv.DictReader(open(sys.argv[3]))}
    n = 0
    for sid in sorted(by):
        v = visits(by[sid])
        if not flag(v, DMAG):
            continue
        n += 1
        t = ap.get(sid, {}).get("teff_gspphot", "")
        hot = bool(t) and float(t) > TEFF_MAX
        print(
            f"{sid}: robust {robust(v, dmag=DMAG)}, Teff {t or 'missing'}, hot {hot} -> {'kept' if robust(v, dmag=DMAG) and not hot else 'rejected'}"
        )
    print(f"flags at dmag {DMAG}: {n}")


main()
