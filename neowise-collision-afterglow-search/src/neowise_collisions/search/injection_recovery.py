"""Injection-recovery of ASASSN-21qj-like infrared afterglows with false_positive_run.py's rule, loaded unchanged.

fetch GAIA_CSV OUT_DIR: NEOWISE single exposures by TAP upload join. inject OUT_DIR: three seeded 2-year plateaus per
star (W2 -0.5, W1 -0.25 mag), recovered at dmag 0.2 by baseline W2 among stars unflagged before."""

import ast
import csv
import json
import random
import statistics as st
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SEED = 20261030
PLATEAU_DAYS = 730
DW2, DW1 = -0.5, -0.25
DRAWS_PER_STAR = 3
BATCH = 150

_src = Path(__file__).with_name("false_positive_run.py").read_text()
_keep: list[ast.stmt] = [
    n
    for n in ast.parse(_src).body
    if isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom))
    or (
        isinstance(n, ast.Assign)
        and all(isinstance(t, (ast.Name, ast.Tuple)) for t in n.targets)
        and ast.unparse(n.targets[0]).isupper()
    )
]
_ns: dict = {}
exec(compile(ast.Module(body=_keep, type_ignores=[]), "false_positive_run.py", "exec"), _ns)
ok, visits, flag, TAP, QUERY = _ns["ok"], _ns["visits"], _ns["flag"], _ns["TAP"], _ns["QUERY"]


def _fetch(args: tuple[int, list[dict], Path]) -> None:
    i, rows, out = args
    raw = out / f"r{i:05d}.csv"
    if raw.exists():
        return
    vot = out / f"r{i:05d}.vot"
    cells = "".join(
        f"<TR><TD>{int(r['source_id'])}</TD><TD>{float(r['ra'])}</TD><TD>{float(r['dec'])}</TD></TR>" for r in rows
    )
    vot.write_text(
        '<?xml version="1.0"?><VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3"><RESOURCE><TABLE>'
        '<FIELD name="sid" datatype="long"/><FIELD name="sra" datatype="double"/><FIELD name="sdec" datatype="double"/>'
        f"<DATA><TABLEDATA>{cells}</TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>"
    )
    tmp = out / f"r{i:05d}.part"
    for k in range(5):
        t0 = time.time()
        cmd = ["curl", "-sS", "--max-time", "1800", "-o", str(tmp), "-F", "UPLOAD=t,param:tbl", "-F", f"tbl=@{vot}"]
        cmd += ["-F", "LANG=ADQL", "-F", "FORMAT=csv", "-F", f"QUERY={QUERY}", TAP]
        p = subprocess.run(cmd, capture_output=True)
        if p.returncode == 0 and tmp.exists() and tmp.read_text(errors="replace")[:3] == "sid":
            tmp.rename(raw)
            vot.unlink()
            print(f"batch {i} ok {len(rows)} stars {time.time() - t0:.0f} s", flush=True)
            return
        time.sleep(60 * (k + 1))
    print(f"batch {i} failed", flush=True)


def _inject(v: list[tuple], *, start: float) -> list[tuple]:
    return [(m, w1 + DW1, w2 + DW2, n) if start <= m < start + PLATEAU_DAYS else (m, w1, w2, n) for m, w1, w2, n in v]


def main() -> None:
    """Fetch NEOWISE exposures or run the injection-recovery count."""
    if sys.argv[1] == "fetch":
        gaia, out = list(csv.DictReader(open(sys.argv[2]))), Path(sys.argv[3])
        out.mkdir(parents=True, exist_ok=True)
        jobs = [(i, gaia[s : s + BATCH], out) for i, s in enumerate(range(0, len(gaia), BATCH))]
        t0 = time.time()
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(_fetch, jobs))
        print(f"fetched {len(gaia)} stars in {time.time() - t0:.0f} s wall, 4 parallel", flush=True)
        return
    out = Path(sys.argv[2])
    by = defaultdict(list)
    for f in sorted(out.glob("r*.csv")):
        for r in csv.DictReader(open(f)):
            if ok(r):
                by[r["sid"]].append(r)
    rng = random.Random(SEED)
    bins: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    skipped = 0
    for sid in sorted(by):
        v = visits(by[sid])
        if flag(v, 0.2) is not True and flag(v, 0.2) is not None:
            w2 = st.median(x[2] for x in v)
            key = f"{int(w2 * 2) / 2:.1f}"
            for _ in range(DRAWS_PER_STAR):
                start = rng.uniform(v[0][0] - PLATEAU_DAYS / 2, v[-1][0] - PLATEAU_DAYS / 2)
                bins[key][0] += 1
                bins[key][1] += bool(flag(_inject(v, start=start), 0.2))
        else:
            skipped += 1
    total = [sum(b[0] for b in bins.values()), sum(b[1] for b in bins.values())]
    print(f"stars with good exposures {len(by)}, not evaluable or flagged before injection {skipped}")
    for key in sorted(bins, key=float):
        n, k = bins[key]
        print(f"W2 {key}-{float(key) + 0.5:.1f}: injections {n} recovered {k} ({k / n:.1%})")
    print(f"all: injections {total[0]} recovered {total[1]} ({total[1] / total[0]:.1%})")
    json.dump({k: v for k, v in bins.items()}, open(out / "injection.json", "w"))


main()
