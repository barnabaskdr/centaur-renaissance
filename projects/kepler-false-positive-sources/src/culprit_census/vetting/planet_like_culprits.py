"""Planet-sized culprit test, frozen in probe.md: which of the 388 new culprits' own folds look like a planet.
fetch writes Gaia DR3 radius and temperature for each culprit; score applies the frozen cuts and prints the verdict.
Usage: planet_like_culprits.py fetch CENSUS_JSONL VET_TSV GAIA_CSV | score CENSUS_JSONL VET_TSV GAIA_CSV"""

import csv
import json
import sys
import urllib.parse
import urllib.request

import numpy as np

TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
R_EARTH_PER_SUN, R_JUP_IN_EARTH = 109.1, 11.21
ODD_EVEN_MAX = 6.7  # the confirmed planets' 99th percentile, probe.md's odd-even test
SEC_SIGMA_MAX = 3.0  # a secondary eclipse at phase 0.5 above this many sigma marks a binary
RP_MAX_RJ = 2.0  # larger than any known planet
HZ = (0.25, 1.8)  # insolation in Earth units, optimistic habitable zone


def _culprits(census: str, *, vet: str) -> list[dict]:
    with open(vet) as fh:
        rows = {r["koi"]: r for r in csv.DictReader(fh, delimiter="\t")}
    out = []
    with open(census) as fh:
        for line in fh:
            rec = json.loads(line)
            r = rows.get(rec["koi"])
            if r is None:
                continue
            src = next(s for s in rec["srcs"] if s["fname"] == r["culprit"])
            out.append({"koi": rec["koi"], "P": rec["P"], "src": src, **r})
    return out


def fetch(census: str, vet: str, dest: str) -> None:
    """Query Gaia DR3 for each culprit's GSP-Phot radius and temperature and FLAME mass."""
    ids = sorted({c["src"]["gaia"].split()[-1] for c in _culprits(census, vet=vet) if c["src"].get("gaia")})
    q = (
        "SELECT source_id, radius_gspphot, teff_gspphot, mass_flame FROM gaiadr3.astrophysical_parameters "
        f"WHERE source_id IN ({','.join(ids)})"
    )
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}).encode()
    with urllib.request.urlopen(TAP, data=data, timeout=300) as r, open(dest, "wb") as fh:
        fh.write(r.read())
    print(f"{len(ids)} culprit ids queried")


def score(census: str, vet: str, gaia: str) -> None:
    """Print each culprit's verdict on the frozen cuts and the counts."""
    with open(gaia) as fh:
        par = {r["source_id"]: r for r in csv.DictReader(fh)}
    tally = {"binary": 0, "no radius": 0, "too large": 0, "planet-sized": 0, "unmeasured": 0}
    hz = []
    for c in _culprits(census, vet=vet):
        s = c["src"]
        oe = float(c["odd_even_sigma"]) if c["odd_even_sigma"] not in ("", "nan") else np.nan
        sig = s["depth"] / s["snr"] if s.get("snr") else np.nan
        sec = s.get("sec")
        sec_sigma = sec / sig if sec is not None and np.isfinite(sec) and np.isfinite(sig) else np.nan
        if not np.isfinite(oe) or s.get("depth", 0) <= 0:
            tally["unmeasured"] += 1
            continue
        if oe > ODD_EVEN_MAX or (np.isfinite(sec_sigma) and sec_sigma > SEC_SIGMA_MAX):
            tally["binary"] += 1
            continue
        p = par.get(s.get("gaia", "").split()[-1], {})
        if not p.get("radius_gspphot"):
            tally["no radius"] += 1
            continue
        rs, teff = float(p["radius_gspphot"]), float(p["teff_gspphot"])
        rp = np.sqrt(s["depth"] * 1e-6) * rs * R_EARTH_PER_SUN
        if rp > RP_MAX_RJ * R_JUP_IN_EARTH:
            tally["too large"] += 1
            continue
        tally["planet-sized"] += 1
        mass = float(p["mass_flame"]) if p.get("mass_flame") else rs
        a_au = (mass * (c["P"] / 365.25) ** 2) ** (1 / 3)
        ins = rs**2 * (teff / 5772) ** 4 / a_au**2
        flag = "HZ" if HZ[0] <= ins <= HZ[1] else ""
        if flag:
            hz.append(c["koi"])
        print(
            f"{c['koi']} {c['culprit']} P {c['P']:.3f} d depth {s['depth']:.0f} ppm R* {rs:.2f} Teff {teff:.0f} "
            f"Rp {rp:.1f} Re S {ins:.2f} odd-even {oe:.1f} sec {sec_sigma:.1f} {flag}"
        )
    print(" ".join(f"{k} {v}" for k, v in tally.items()))
    print(f"planet-sized in the habitable zone: {len(hz)} {' '.join(hz)}")


if __name__ == "__main__":
    (fetch if sys.argv[1] == "fetch" else score)(sys.argv[2], sys.argv[3], sys.argv[4])
