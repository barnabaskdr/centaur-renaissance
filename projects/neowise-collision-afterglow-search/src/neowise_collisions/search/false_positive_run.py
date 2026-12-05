"""Preregistered false-positive run: the afterglow_base_rate.py rule, unchanged, on 100,000 random Gaia FGK dwarfs from
the wide parent. fetch: NEOWISE single exposures by IRSA TAP upload join (3"), batches of 150, 4 at a time, reduced per
batch; raw rows kept only for stars flagged at any dmag. Primary threshold dmag 0.2; 0.1, 0.3 and 0.5 secondary. Usage:
python -I false_positive_run.py GAIA_CSV OUT_DIR"""

import csv
import json
import statistics as st
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TAP = "https://irsa.ipac.caltech.edu/TAP/sync"
COLS = "u.sid,p.ra,p.dec,p.mjd,p.w1mpro,p.w1sigmpro,p.w2mpro,p.w2sigmpro,p.qual_frame,p.cc_flags,p.nb,p.na,p.qi_fact,p.saa_sep,p.moon_masked"
QUERY = (
    f"SELECT {COLS} FROM neowiser_p1bs_psd p, TAP_UPLOAD.t u "
    "WHERE CONTAINS(POINT('ICRS',p.ra,p.dec),CIRCLE('ICRS',u.sra,u.sdec,0.000833333))=1"
)
DMAGS, BATCH = (0.1, 0.2, 0.3, 0.5), 150


def ok(r: dict[str, str]) -> bool:
    """Return whether an exposure has numeric W1 and W2 magnitudes."""
    try:
        float(r["w1mpro"])
        float(r["w2mpro"])
    except ValueError:
        return False
    return (
        r["qual_frame"] in ("5", "10")
        and r["cc_flags"][:2] == "00"
        and float(r["qi_fact"]) >= 0.9
        and float(r["saa_sep"]) > 0
        and r["moon_masked"][:2] == "00"
        and r["nb"] == "1"
    )


def visits(rs: list[dict[str, str]]) -> list[tuple[float, float, float, int]]:
    """Group exposures into visits split by 30-day gaps as (mjd, W1, W2, n) medians."""
    rs = sorted(rs, key=lambda r: float(r["mjd"]))
    out = []
    cur = []
    for r in rs:
        if cur and float(r["mjd"]) - float(cur[-1]["mjd"]) > 30:
            out.append(cur)
            cur = []
        cur.append(r)
    if cur:
        out.append(cur)
    return [
        (
            st.median(float(r["mjd"]) for r in v),
            st.median(float(r["w1mpro"]) for r in v),
            st.median(float(r["w2mpro"]) for r in v),
            len(v),
        )
        for v in out
        if len(v) >= 3
    ]


def flag(V: list[tuple[float, float, float, int]], dmag: float) -> bool | None:
    """Flag two consecutive visits brighter in W2 by dmag and redder; None under 8 visits."""
    if len(V) < 8:
        return None
    base = sorted(V, key=lambda v: -v[2])[:3]
    b2 = st.median(v[2] for v in base)
    bc = st.median(v[1] - v[2] for v in base)
    run = 0
    best = 0
    for v in V:
        if b2 - v[2] >= dmag and (v[1] - v[2]) - bc >= 0.1:
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best >= 2


def batch(args: tuple[int, list[dict[str, str]], Path]) -> None:
    """Fetch one batch's NEOWISE exposures by IRSA TAP upload join and write its flags."""
    i, rows, out = args
    done = out / f"b{i:05d}.json"
    if done.exists():
        return
    vot = out / f"b{i:05d}.vot"
    raw = out / f"b{i:05d}.csv"
    vot.write_text(
        '<?xml version="1.0"?><VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3"><RESOURCE><TABLE>'
        '<FIELD name="sid" datatype="long"/><FIELD name="sra" datatype="double"/><FIELD name="sdec" datatype="double"/><DATA><TABLEDATA>'
        + "".join(
            f"<TR><TD>{int(r['source_id'])}</TD><TD>{float(r['ra'])}</TD><TD>{float(r['dec'])}</TD></TR>" for r in rows
        )
        + "</TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>"
    )
    for k in range(5):
        p = subprocess.run(
            [
                "curl",
                "-sS",
                "--max-time",
                "1800",
                "-o",
                str(raw),
                "-F",
                "UPLOAD=t,param:tbl",
                "-F",
                f"tbl=@{vot}",
                "-F",
                "LANG=ADQL",
                "-F",
                "FORMAT=csv",
                "-F",
                f"QUERY={QUERY}",
                TAP,
            ],
            capture_output=True,
        )
        if p.returncode == 0 and raw.exists() and raw.read_text(errors="replace")[:3] == "sid":
            break
        time.sleep(60 * (k + 1))
    else:
        print(f"batch {i} failed", flush=True)
        return
    by = defaultdict(list)
    with open(raw) as fh:
        for r in csv.DictReader(fh):
            if ok(r):
                by[r["sid"]].append(r)
    res, keep = {}, []
    for r in rows:
        sid = str(int(r["source_id"]))
        V = visits(by.get(sid, []))
        fl = {str(d): flag(V, d) for d in DMAGS}
        res[sid] = {"exposures": len(by.get(sid, [])), "visits": len(V), **fl}
        if any(fl.values()):
            keep.append(sid)
    if keep:
        with open(raw) as fh, open(out / f"flagged_b{i:05d}.csv", "w") as w:
            lines = fh.readlines()
            w.write(lines[0])
            w.writelines(ln for ln in lines[1:] if ln.split(",", 1)[0] in keep)
    raw.unlink()
    vot.unlink()
    done.write_text(json.dumps(res))
    print(f"batch {i} ok {len(by)} stars with good exposures, {len(keep)} flagged", flush=True)


gaia, out = list(csv.DictReader(open(sys.argv[1]))), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
jobs = [(i, gaia[s : s + BATCH], out) for i, s in enumerate(range(0, len(gaia), BATCH))]
with ThreadPoolExecutor(4) as pool:
    list(pool.map(batch, jobs))
res = {}
for f in sorted(out.glob("b*.json")):
    res.update(json.loads(f.read_text()))
ev = [v for v in res.values() if v["0.2"] is not None]
summary = {
    "stars": len(gaia),
    "batches_done": len(list(out.glob("b*.json"))),
    "with_good_exposure": sum(v["exposures"] > 0 for v in res.values()),
    "evaluable": len(ev),
    **{f"flagged_dmag_{d}": sum(bool(v[str(d)]) for v in ev) for d in DMAGS},
}
(out / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
