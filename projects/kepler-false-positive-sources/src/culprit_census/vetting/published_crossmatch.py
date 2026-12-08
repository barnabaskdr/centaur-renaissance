"""Are the planet-like culprits already published? Frozen in probe.md on 2026-11-14 before any match is computed: the
FPP run's validated and likely-planet culprits against Bienias and Szabó's background planet candidates (arXiv
2501.09152) and background eclipsing binaries (arXiv 2107.04488, its EDR3_upload_list.csv), by Gaia id and position.
Usage: published_crossmatch.py VETTING_TXT CENSUS_JSONL FPP_DIR BS2021_CSV"""

import csv
import glob
import json
import sys

from culprit_census.vetting.archive_vetting import GAIA, _period_match, _sep_as, _tap

# The seven hot-Jupiter hosts named in 2501.09152's text, as Gaia DR3 ids; its periods span 2.5089-4.7918 d.
BS2025 = ("2078315162505745920", "2079369937757906688", "2085335681690420608", "2100325529865507712",
          "2100980735718445312", "2126910621514995968", "2128959007378441472")  # fmt: skip
BS2025_P = (2.5089, 4.7918)
PIXEL_AS = 4.0  # one Kepler pixel: two sources closer than this share the pixel the culprit was measured in
PLANET = ("validated", "likely planet")


def _ours(vet: str, census: str, fpp_dir: str) -> list[dict]:
    with open(vet) as fh:
        named = {ln.split()[0]: ln.split()[1] for ln in fh if ln.rstrip().endswith("-> candidate")}
    rows = {}
    for path in sorted(glob.glob(f"{fpp_dir}/*.jsonl")):
        with open(path) as fh:
            for r in map(json.loads, fh):
                if "fpp" in r and r["koi"] in named:
                    rows[r["koi"]] = r
    out = []
    with open(census) as fh:
        for rec in map(json.loads, fh):
            r = rows.get(rec["koi"])
            if r and r["call"] in PLANET:
                src = next(s for s in rec["srcs"] if s["fname"] == named[rec["koi"]])
                out.append({"koi": rec["koi"], "gaia": src["gaia"].split()[-1], "P": float(rec["P"]), "fpp": r["fpp"]})
    return out


def _bs2021(path: str) -> list[dict]:
    out, last = [], None
    with open(path, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if r["KIC"]:
                last = {"kic": r["KIC"], "P": float(r["PDM Period"])}
            if last and r["Gaia Candidate(s)"]:
                out.append({**last, "gaia": r["Gaia Candidate(s)"].split()[-1]})
    return out


def main() -> None:
    """Print each planet-like culprit's matches in both lists and the frozen call."""
    ours = _ours(*sys.argv[1:4])
    ebs = _bs2021(sys.argv[4])
    ids = sorted({o["gaia"] for o in ours} | {e["gaia"] for e in ebs} | set(BS2025))
    query = f"SELECT source_id, ra, dec FROM gaiadr3.gaia_source WHERE source_id IN ({','.join(ids)})"
    pos = {r["source_id"]: (float(r["ra"]), float(r["dec"])) for r in _tap(GAIA, query=query)}
    print(f"{len(ours)} planet-like culprits; {len(BS2025)} 2025 candidates; {len(ebs)} 2021 binary-source rows")
    published = 0
    for o in sorted(ours, key=lambda o: o["fpp"]):
        hits = []
        for g in BS2025:
            sep = _sep_as(*pos[o["gaia"]], *pos[g]) if g in pos and o["gaia"] in pos else 99.0
            if g == o["gaia"] or sep <= PIXEL_AS:
                p_ok = BS2025_P[0] / 1.01 <= o["P"] <= BS2025_P[1] * 1.01
                hits.append(f'2025 candidate {g} at {sep:.1f}" ({"period in range" if p_ok else "period outside"})')
                published += g == o["gaia"] and p_ok
        for e in ebs:
            sep = _sep_as(*pos[o["gaia"]], *pos[e["gaia"]]) if e["gaia"] in pos and o["gaia"] in pos else 99.0
            if e["gaia"] == o["gaia"] or sep <= PIXEL_AS:
                p_ok = _period_match(o["P"], q=e["P"])
                hits.append(f"2021 binary KIC {e['kic']} {e['gaia']} at {sep:.1f}\", P {e['P']:.4f} d "
                            f"({'period match' if p_ok else 'no period match'})")  # fmt: skip
                published += e["gaia"] == o["gaia"] and p_ok
        print(f"{o['koi']} Gaia DR3 {o['gaia']} P {o['P']:.4f} d FPP {o['fpp']:.3g}: {'; '.join(hits) or 'no match'}")
    print(f"Call: {published} culprit(s) already published by source and period; the rest are new (decides)")


if __name__ == "__main__":
    main()
