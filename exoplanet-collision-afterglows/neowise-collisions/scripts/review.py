"""The light-curve review fixed in probe.md on 2026-11-13, before any survivor is opened: four scripted checks against
the record's Risks (long-period variables, repeating variables, a pre-existing infrared excess, a quasar or galaxy in
the beam), then each survivor's visit table printed for the eye check.
Usage: review.py VET_DIR OUT_TSV   (reads VET_DIR's neighbours*.tsv, flagged_irsa shards and parent positions)"""

import ast
import csv
import io
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import httpx

from research_kit.containers import members

# fp100k.py and vet_flags.py run on import, so their frozen functions are loaded from source, as vet_flags.py does.
_ns: dict = {}
for _name in ("fp100k.py", "vet_flags.py"):
    _body: list[ast.stmt] = [n for n in ast.parse(Path(__file__).with_name(_name).read_text()).body
             if isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom))]  # fmt: skip
    exec(compile(ast.Module(body=_body, type_ignores=[]), _name, "exec"), _ns)
ok, visits, robust = _ns["ok"], _ns["visits"], _ns["robust"]

TAP = "https://gaia.ari.uni-heidelberg.de/tap/sync"
DMAG = 0.2
EXCESS_W1W2 = 0.25  # baseline W1-W2 at or above this is a pre-existing excess: a Sun-like photosphere sits near 0.05
BEAM_AS = 8.0


def _query(query: str) -> list[dict]:
    for attempt in range(5):
        try:
            r = httpx.post(TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query},
                           timeout=120)  # fmt: skip
            r.raise_for_status()
            return list(csv.DictReader(io.StringIO(r.text)))
        except httpx.HTTPError:
            if attempt == 4:
                raise
            time.sleep(10)
    raise RuntimeError("the TAP retries ended without a result")


def _runs(V: list[tuple]) -> int:
    """Count separate brightening runs of two or more visits under the robust baseline."""
    base = sorted(V, key=lambda v: -v[2])[: max(3, len(V) // 2)]
    b2 = sorted(v[2] for v in base)[len(base) // 2]
    bc = sorted(v[1] - v[2] for v in base)[len(base) // 2]
    runs = run = 0
    for v in [*V, None]:
        if v is not None and b2 - v[2] >= DMAG and (v[1] - v[2]) - bc >= 0.1:
            run += 1
        else:
            runs += run >= 2
            run = 0
    return runs


def _baseline_colour(V: list[tuple]) -> float:
    base = sorted(V, key=lambda v: -v[2])[: max(3, len(V) // 2)]
    return sorted(v[1] - v[2] for v in base)[len(base) // 2]


def main() -> None:
    """Run the scripted checks, write one row per survivor, and print each visit table."""
    vet, out = Path(sys.argv[1]), sys.argv[2]
    nb = {r["source_id"]: r["verdict"] for r in csv.DictReader(open(vet / "neighbours.tsv"), delimiter="\t")}
    nb |= {r["source_id"]: r["verdict"] for r in csv.DictReader(open(vet / "neighbours_allwise.tsv"), delimiter="\t")}
    sids = sorted(s for s, v in nb.items() if v != "neighbour")
    want = set(sids)
    raw: dict[str, list[dict]] = {s: [] for s in sids}
    for _, blob in members(vet / "flagged_irsa", "flagged_*.csv"):
        for r in csv.DictReader(io.StringIO(blob.decode())):
            if r["sid"] in want and ok(r):
                raw[r["sid"]].append(r)
    ids = ",".join(sids)
    lpv = {
        r["source_id"]
        for r in _query(f"SELECT source_id FROM gaiadr3.vari_long_period_variable WHERE source_id IN ({ids})")
    }
    q = f"SELECT source_id, best_class_name FROM gaiadr3.vari_classifier_result WHERE source_id IN ({ids})"
    cls = {r["source_id"]: r["best_class_name"] for r in _query(q)}
    pos = {
        r["source_id"]: r
        for r in _query(f"SELECT source_id, ra, dec FROM gaiadr3.gaia_source WHERE source_id IN ({ids})")
    }
    rows = []
    for sid in sids:
        p = pos[sid]
        cone = f"CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', {p['ra']}, {p['dec']}, {BEAM_AS / 3600})) = 1"
        agn = [
            r["source_id"]
            for t in ("qso_candidates", "galaxy_candidates")
            for r in _query(
                f"SELECT g.source_id FROM gaiadr3.gaia_source g JOIN gaiadr3.{t} q USING (source_id) WHERE {cone}"
            )
        ]
        V = visits(raw[sid])
        c = cls.get(sid, "")
        why = []
        if sid in lpv or c.startswith("LPV"):
            why.append("LPV")
        if c.startswith("YSO"):
            why.append("YSO")
        if _runs(V) > 1:
            why.append("repeating")
        if _baseline_colour(V) >= EXCESS_W1W2:
            why.append("prior-excess")
        if agn:
            why.append("qso-or-galaxy")
        if not robust(V, DMAG):
            raise RuntimeError(
                f"{sid} no longer flags under the robust baseline: the raw rows differ from the vetting's"
            )
        rows.append({"source_id": sid, "neighbours": nb[sid], "gaia_class": c, "baseline_w1w2": f"{_baseline_colour(V):.3f}",
                     "runs": _runs(V), "scripted": ",".join(why) or "pass"})  # fmt: skip
        print(f"\n## {sid} ({nb[sid]}; Gaia class {c or 'none'}): {', '.join(why) or 'passes the scripted checks'}")
        for m, w1, w2, n in V:
            print(f"{(datetime(1858, 11, 17) + timedelta(days=m)).date()} {n:3d} {w1:6.3f} {w2:6.3f} {w1 - w2:6.3f}")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"\nreviewed {len(rows)}; pass the scripted checks {sum(r['scripted'] == 'pass' for r in rows)}")


if __name__ == "__main__":
    main()
