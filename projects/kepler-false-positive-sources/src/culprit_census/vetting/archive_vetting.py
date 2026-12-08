"""Vetting of the planet-sized culprits, frozen in probe.md: archive, TESS, Gaia and SIMBAD checks, then duration.
fetch writes one JSON of outside facts per culprit; score applies the frozen kills in order and prints each verdict.
Usage: archive_vetting.py fetch PLANETS_TXT CENSUS_JSONL EB_TSV OUT_JSON | score PLANETS_TXT OUT_JSON"""

import csv
import io
import json
import math
import sys
import time
import urllib.parse
import urllib.request

GAIA = "https://gea.esac.esa.int/tap-server/tap/sync"
NEA = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
SIMBAD = "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync"  # Strasbourg TAP returned 404 on 2026-11-13
RATIOS = (0.5, 1.0, 2.0)  # an eclipsing binary at twice or half the KOI period matches too
RATIO_TOL = 0.01
RUWE_MAX = 1.4  # Gaia's single-star fit is poor above this: an unresolved companion
DUR_FACTOR = 1.5  # a transit longer than this times the central-transit maximum does not fit the star
TOI_RADIUS_AS, PS_RADIUS_AS, SIMBAD_RADIUS_AS = 21.0, 3.0, 2.0  # one TESS pixel; Gaia-level match otherwise


def _tap(url: str, *, query: str) -> list[dict]:
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}).encode()
    with urllib.request.urlopen(url, data=data, timeout=300) as r:
        return list(csv.DictReader(io.StringIO(r.read().decode())))


def _planet_sized(path: str) -> list[dict]:
    out = []
    with open(path) as fh:
        for line in fh:
            f = line.split()
            if len(f) > 10 and f[2] == "P" and "Rp" in f:
                at = {k: float(f[f.index(k) + 1]) for k in ("R*", "Rp", "S")}
                out.append({"koi": f[0], "culprit": f[1], "P": float(f[3]), "rs": at["R*"], "rp": at["Rp"], "S": at["S"],
                            "hz": f[-1] == "HZ"})  # fmt: skip
    return out


def _sep_as(ra1: float, de1: float, ra2: float, de2: float) -> float:
    d = math.radians
    c = math.sin(d(de1)) * math.sin(d(de2)) + math.cos(d(de1)) * math.cos(d(de2)) * math.cos(d(ra1 - ra2))
    return math.degrees(math.acos(min(1.0, c))) * 3600


def _period_match(p: float, *, q: float) -> bool:
    return any(abs(q / (p * r) - 1) <= RATIO_TOL for r in RATIOS)


def fetch(planets: str, census: str, eb_tsv: str, out: str) -> None:
    """Gather each culprit's Gaia fit, catalogued binaries, archive planets, TOIs, SIMBAD type and KOI duration."""
    rows = _planet_sized(planets)
    gaia_id = {}
    with open(census) as fh:
        for line in fh:
            rec = json.loads(line)
            for s in rec["srcs"]:
                gaia_id[(rec["koi"], s["fname"])] = s.get("gaia", "").split()[-1] if s.get("gaia") else ""
    ids = sorted({gaia_id[(r["koi"], r["culprit"])] for r in rows} - {""})
    g = {x["source_id"]: x for x in _tap(GAIA, query="SELECT source_id, ra, dec, ruwe, non_single_star, phot_g_mean_mag "
                                         f"FROM gaiadr3.gaia_source WHERE source_id IN ({','.join(ids)})")}  # fmt: skip
    veb = {x["source_id"] for x in _tap(GAIA, query="SELECT source_id FROM gaiadr3.vari_eclipsing_binary "
                                        f"WHERE source_id IN ({','.join(ids)})")}  # fmt: skip
    with open(eb_tsv) as fh:
        ebs = list(csv.DictReader((ln for ln in fh if not ln.startswith("#")), delimiter="\t"))
    toi = _tap(NEA, query="SELECT toi, tfopwg_disp, ra, dec, pl_orbper FROM toi")
    ps = _tap(NEA, query="SELECT pl_name, ra, dec, pl_orbper FROM ps WHERE default_flag = 1")
    kois = ",".join(f"'{r['koi']}'" for r in rows)
    dur = {x["kepoi_name"]: x for x in _tap(NEA, query="SELECT kepoi_name, koi_duration, koi_impact FROM cumulative "
                                            f"WHERE kepoi_name IN ({kois})")}  # fmt: skip
    facts = {}
    for r in rows:
        sid = gaia_id[(r["koi"], r["culprit"])]
        x = g.get(sid, {})
        f = {"gaia": sid, "ruwe": x.get("ruwe", ""), "nss": x.get("non_single_star", ""), "gaia_veb": sid in veb,
             "duration_h": dur.get(r["koi"], {}).get("koi_duration", ""), "toi": [], "ps": [],
             "simbad": []}  # fmt: skip
        kic = r["culprit"].split("-")[1].lstrip("0") if r["culprit"].startswith("kic-") else ""
        f["eb"] = [e["per"] for e in ebs if kic and e["kic"] == kic]
        if x.get("ra"):
            ra, de = float(x["ra"]), float(x["dec"])
            for name, table, rad, key in (("toi", toi, TOI_RADIUS_AS, "toi"), ("ps", ps, PS_RADIUS_AS, "pl_name")):
                near = [(t, _sep_as(ra, de, float(t["ra"]), float(t["dec"]))) for t in table
                        if t["ra"] and abs(float(t["dec"]) - de) < 0.01]  # fmt: skip
                f[name] = [{"id": t[key], "P": t["pl_orbper"], "sep": round(d, 1), "disp": t.get("tfopwg_disp", "")}
                           for t, d in near if d <= rad]  # fmt: skip
            q = ("SELECT main_id, otype FROM basic WHERE CONTAINS(POINT('ICRS', ra, dec), "
                 f"CIRCLE('ICRS', {ra}, {de}, {SIMBAD_RADIUS_AS / 3600})) = 1")  # fmt: skip
            f["simbad"] = [{"id": s["main_id"], "otype": s["otype"]} for s in _tap(SIMBAD, query=q)]
            time.sleep(0.3)
        facts[f"{r['koi']} {r['culprit']}"] = f
        print(r["koi"], r["culprit"], len(f["eb"]), len(f["toi"]), len(f["ps"]), len(f["simbad"]), flush=True)
    with open(out, "w") as fh:
        json.dump(facts, fh, indent=1)


def score(planets: str, facts_path: str) -> None:
    """Apply the frozen kills in order and print each culprit's verdict and the tally."""
    with open(facts_path) as fh:
        facts = json.load(fh)
    tally: dict[str, int] = {}
    for r in _planet_sized(planets):
        f = facts[f"{r['koi']} {r['culprit']}"]
        dur = float(f["duration_h"]) if f["duration_h"] else math.nan
        mass = r["rs"]  # main-sequence mass-radius, solar units; the duration test is a factor-1.5 cut
        tmax = 13.0 * (r["P"] / 365.25) ** (1 / 3) * (mass / r["rs"] ** 3) ** (-1 / 3)
        if (
            any(_period_match(r["P"], q=float(p)) for p in f["eb"])
            or f["gaia_veb"]
            or any(s["otype"].startswith("EB") for s in f["simbad"])
        ):
            v = "catalogued binary"
        elif any(p["P"] and _period_match(r["P"], q=float(p["P"])) for p in f["ps"]):
            v = "known planet"
        elif (f["ruwe"] and float(f["ruwe"]) > RUWE_MAX) or (f["nss"] and int(f["nss"]) > 0):
            v = "gaia multiple"
        elif math.isfinite(dur) and dur > DUR_FACTOR * tmax:
            v = "duration too long"
        else:
            v = "candidate"
        tess = [t for t in f["toi"] if t["P"] and _period_match(r["P"], q=float(t["P"]))]
        tally[v] = tally.get(v, 0) + 1
        print(
            f"{r['koi']} {r['culprit']} P {r['P']:.3f} Rp {r['rp']:.1f} S {r['S']:.2f} {'HZ ' if r['hz'] else ''}"
            f"dur {dur:.1f}/{tmax:.1f} h ruwe {f['ruwe'] or '-'} TESS {','.join(t['id'] for t in tess) or '-'} -> {v}"
        )
    print(" ".join(f"{k} {n}" for k, n in sorted(tally.items())))


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    else:
        score(sys.argv[2], sys.argv[3])
