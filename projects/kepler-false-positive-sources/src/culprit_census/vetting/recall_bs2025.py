"""Could the census have found Bienias and Szabó's seven 2025 background candidates? Frozen in probe.md on 2026-11-15
before any position is fetched: each candidate's Gaia id is looked up among the census's listed neighbours, and its
Gaia position against every KOI host of the cumulative table. Usage: recall_bs2025.py CENSUS_JSONL CLASSIFY_TXT"""

import json
import sys

from culprit_census.vetting.archive_vetting import GAIA, _sep_as, _tap
from culprit_census.vetting.published_crossmatch import BS2025

NEA = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
REACH_AS = 30.0  # the census's neighbour radius around each host


def main() -> None:
    """Print each candidate's census row and class, or the nearest KOI host and its disposition."""
    census, classify = sys.argv[1:3]
    with open(classify) as fh:
        cls = {ln.split()[1]: ln.split("-> ")[1].split()[0] for ln in fh if "-> " in ln}
    listed = {}
    with open(census) as fh:
        for rec in map(json.loads, fh):
            for s in rec["srcs"]:
                gid = s["gaia"].split()[-1]
                if gid in BS2025:
                    listed.setdefault(gid, []).append((rec["koi"], round(s.get("dist", 0), 1), s.get("snr")))
    pos = {r["source_id"]: (float(r["ra"]), float(r["dec"])) for r in _tap(GAIA, query="SELECT source_id, ra, dec FROM "
           f"gaiadr3.gaia_source WHERE source_id IN ({','.join(BS2025)})")}  # fmt: skip
    kois = _tap(NEA, query="SELECT kepoi_name, ra, dec, koi_disposition, koi_fpflag_co FROM cumulative")
    reached = 0
    for g in BS2025:
        near = sorted(
            ((_sep_as(*pos[g], float(k["ra"]), float(k["dec"])), k) for k in kois if g in pos), key=lambda t: t[0]
        )
        near = [(d, k) for d, k in near if d <= REACH_AS] or near[:1]
        hosts = "; ".join(f'{k["kepoi_name"]} {d:.1f}" {k["koi_disposition"]} co={k["koi_fpflag_co"]}' for d, k in near)
        rows = listed.get(g, [])
        reached += bool(rows)
        seen = ", ".join(f'{koi} d={d}" snr={snr} class={cls.get(koi)}' for koi, d, snr in rows) or "not listed"
        print(f"{g}: census {seen} | KOI hosts {hosts}")
    print(f"Call: {reached} of {len(BS2025)} candidates are listed neighbours of a census KOI (decides)")


if __name__ == "__main__":
    main()
