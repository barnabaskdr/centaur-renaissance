"""The optical check fixed in probe.md on 2026-11-14, before any survivor's optical data is read: does the star dim,
brighten or stay flat in ZTF and ASAS-SN while its W2 excess lasts, and what SIMBAD calls it.
Usage: optical_dimming.py VET_DIR OUT_TSV   (reads VET_DIR's review.tsv, eye_rejected.txt, flagged_irsa)"""

import csv
import io
import statistics as st
import sys
import time
from pathlib import Path

import httpx
from probe_common.containers import members
from pyasassn.client import SkyPatrolClient

from neowise_collisions.vetting.light_curve_review import DMAG, _query, ok, visits

ZTF = "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves"
SIMBAD = "https://simbad.harvard.edu/simbad/sim-tap/sync"
MATCH_AS = 3.0  # an optical source or SIMBAD object this close to the Gaia position is the star
EDGE_D = 90  # days added either side of the episode's first and last bright visit; baseline keeps twice this away
SHIFT, SIGMAS, MIN_PTS = 0.05, 3.0, 5  # mag; a band calls dimming or brightening past both lines, on 5+ points a side
ASASSN_BRIGHT = 11.0  # ASAS-SN saturates brighter than this baseline median, so the band is not used
REJECT = ("YSO", "TT*", "Or*", "Ae*", "Y*O", "Y*?", "AGN", "QSO", "Sy1", "Sy2", "G", "LP*", "Mi*", "LP?", "RS*", "EB*",
          "Be*", "BY*")  # fmt: skip


# Return the first and last MJD of the robust-baseline brightening runs of two or more visits.
def _episode(V: list[tuple]) -> tuple[float, float]:
    base = sorted(V, key=lambda v: -v[2])[: max(3, len(V) // 2)]
    b2, bc = st.median(v[2] for v in base), st.median(v[1] - v[2] for v in base)
    hot = [b2 - v[2] >= DMAG and (v[1] - v[2]) - bc >= 0.1 for v in V]
    keep = [V[i][0] for i in range(len(V)) if hot[i] and ((i > 0 and hot[i - 1]) or (i + 1 < len(V) and hot[i + 1]))]
    return min(keep), max(keep)


def _call(pts: list[tuple[float, float]], *, lo: float, hi: float) -> tuple[str, float | None, int, int]:
    inn = [m for t, m in pts if lo - EDGE_D <= t <= hi + EDGE_D]
    out = [m for t, m in pts if t < lo - 2 * EDGE_D or t > hi + 2 * EDGE_D]
    if len(inn) < MIN_PTS or len(out) < MIN_PTS:
        return "uncovered", None, len(inn), len(out)
    d = st.median(inn) - st.median(out)
    err = 1.2533 * 1.4826 * st.median(abs(m - st.median(out)) for m in out) * (1 / len(inn) + 1 / len(out)) ** 0.5
    big = abs(d) >= SHIFT and abs(d) >= SIGMAS * err
    return ("dims" if d > 0 else "brightens") if big else "flat", d, len(inn), len(out)


def _ztf(client: httpx.Client, *, ra: float, dec: float) -> dict[str, list[tuple[float, float]]]:
    pos = f"CIRCLE {ra} {dec} {MATCH_AS / 3600}"
    r = client.get(ZTF, params={"POS": pos, "BANDNAME": "g,r", "FORMAT": "csv"})
    r.raise_for_status()
    out: dict[str, list[tuple[float, float]]] = {}
    for x in csv.DictReader(io.StringIO(r.text)):
        if x["catflags"] == "0" and float(x["magerr"]) < 0.1:
            out.setdefault(f"ZTF {x['filtercode'][1]}", []).append((float(x["mjd"]), float(x["mag"])))
    return out


def _asassn(sp: SkyPatrolClient, *, ra: float, dec: float) -> dict[str, list[tuple[float, float]]]:
    cat = sp.cone_search(ra_deg=ra, dec_deg=dec, radius=MATCH_AS, units="arcsec", catalog="master_list")
    if cat is None or len(cat) == 0:
        return {}
    lc = sp.query_list([int(cat.iloc[0]["asas_sn_id"])], catalog="master_list", id_col="asas_sn_id", download=True,
                       threads=1)  # fmt: skip
    if lc is None:
        return {}
    out: dict[str, list[tuple[float, float]]] = {}
    for x in lc.data.itertuples():
        if x.quality == "G" and x.mag_err < 0.1:
            out.setdefault(f"ASAS-SN {x.phot_filter}", []).append((x.jd - 2400000.5, x.mag))
    return {k: v for k, v in out.items() if st.median(m for _, m in v) >= ASASSN_BRIGHT}


def _simbad(client: httpx.Client, *, ra: float, dec: float) -> str:
    near = f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra}, {dec}))"
    q = f"SELECT TOP 1 main_id, otype, {near} AS d FROM basic WHERE {near} < {MATCH_AS / 3600} ORDER BY d"
    r = client.get(SIMBAD, params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q})
    r.raise_for_status()
    rows = list(csv.DictReader(io.StringIO(r.text)))
    return f"{rows[0]['main_id']} [{rows[0]['otype']}]" if rows else ""


def main() -> None:
    """Run the optical and SIMBAD checks on every survivor the review left, one TSV row each."""
    vet, out_tsv = Path(sys.argv[1]), sys.argv[2]
    rej = set((vet / "eye_rejected.txt").read_text().split())
    sids = [r["source_id"] for r in csv.DictReader(open(vet / "review.tsv"), delimiter="\t")
            if r["scripted"] == "pass" and r["source_id"] not in rej]  # fmt: skip
    want = set(sids)
    raw: dict[str, list[dict]] = {s: [] for s in sids}
    for _, blob in members(vet / "flagged_irsa", "flagged_*.csv"):
        for r in csv.DictReader(io.StringIO(blob.decode())):
            if r["sid"] in want and ok(r):
                raw[r["sid"]].append(r)
    pos = {r["source_id"]: r for r in _query(
        f"SELECT source_id, ra, dec FROM gaiadr3.gaia_source WHERE source_id IN ({','.join(sids)})")}  # fmt: skip
    sp = SkyPatrolClient()
    rows = []
    with httpx.Client(timeout=180) as client:
        for sid in sids:
            ra, dec = float(pos[sid]["ra"]), float(pos[sid]["dec"])
            lo, hi = _episode(visits(raw[sid]))
            bands = _ztf(client, ra=ra, dec=dec) | _asassn(sp, ra=ra, dec=dec)
            calls = {b: _call(p, lo=lo, hi=hi) for b, p in sorted(bands.items())}
            simbad = _simbad(client, ra=ra, dec=dec)
            otype = simbad.rsplit("[", 1)[-1].rstrip("]") if simbad else ""
            seen = [c for c, *_ in calls.values() if c != "uncovered"]
            verdict = ("simbad-reject" if otype in REJECT else "brightens" if "brightens" in seen
                       else "dims" if "dims" in seen else "flat" if seen else "uncovered")  # fmt: skip
            rows.append({"source_id": sid, "episode_mjd": f"{lo:.0f}-{hi:.0f}", "simbad": simbad, "verdict": verdict,
                         "bands": "; ".join(f"{b} {c} {'' if d is None else f'{d:+.3f}'} ({n_in}/{n_out})"
                                            for b, (c, d, n_in, n_out) in calls.items())})  # fmt: skip
            print(f"{sid}: {verdict}; {rows[-1]['bands'] or 'no optical light curve'}; SIMBAD {simbad or 'none'}")
            time.sleep(1)
    with open(out_tsv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(
        {v: sum(r["verdict"] == v for r in rows) for v in ("dims", "flat", "brightens", "simbad-reject", "uncovered")}
    )


if __name__ == "__main__":
    main()
