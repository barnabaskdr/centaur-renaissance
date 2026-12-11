"""Post-hoc checks the cold reads asked for on the 304 catalogue rows; none was preregistered. outside: Gaia radius
bounds, Gaia and Kepler eclipsing-binary membership, SIMBAD within 2 arcsec; lcs: odd-even on control neighbours
carrying a host planet's signal; eclipses: covered eclipses per culprit; summary; agree: agreement and depth splits.
Arguments: outside | lcs | eclipses | summary | agree | fpp | trace | filtered; run from the probe folder"""

import csv
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from astropy.io import fits
from astropy.io.votable import parse_single_table

from culprit_census.census.erratum_recount import corrected
from culprit_census.vetting.archive_vetting import NEA, SIMBAD, _tap
from culprit_census.vetting.odd_even import _depth, _fetch

OUT = "out"


# The first column of both VizieR exports is the KIC number; units and dashes rows are not digits.
def _eb_kics() -> set[str]:
    kics: set[str] = set()
    for path in ("out/kepler_ebs_kirk2016.tsv", "out/kepler_ebs_villanova2019.tsv"):
        with open(f"{OUT}/{path}") as fh:
            kics |= {c for ln in fh if (c := ln.split("\t")[0].strip()).isdigit()}
    return kics


# ESA's TAP sync endpoint served its web page instead of results on 2026-11-29; AIP mirrors Gaia DR3.
AIP = "https://gaia.aip.de/tap/sync"
MIN_IN = 1  # an eclipse counts as covered with a good point within 0.35 durations; 3 failed every eclipse under ~2.5 h


def _gaia(query: str) -> list[dict]:
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "QUERY": query}).encode()
    for wait in (60, 120, 240, 0):  # AIP answers 429 to bursts
        try:
            with urllib.request.urlopen(AIP, data=data, timeout=600) as r:
                tab = parse_single_table(io.BytesIO(r.read()))
            return [
                {f.name: str(row[f.ID or f.name]) for f in tab.fields} for row in tab.array
            ]  # source_id's ID is datalinkID
        except urllib.error.HTTPError as err:
            if err.code != 429 or not wait:
                raise
            time.sleep(wait)
    raise RuntimeError("AIP kept answering 429")


def _catalogue() -> list[dict]:
    return list(csv.DictReader(open(f"{OUT}/catalogue.csv")))


def _ephem(kois: list[str]) -> dict[str, dict]:
    names = ",".join(f"'{k}'" for k in sorted(set(kois)))
    q = f"SELECT kepoi_name, koi_period, koi_time0bk, koi_duration FROM cumulative WHERE kepoi_name IN ({names})"
    return {r["kepoi_name"]: r for r in _tap(NEA, query=q)}


def outside() -> None:
    """Write each culprit's Gaia radius bounds, binary-catalogue membership and SIMBAD objects within 2 arcsec."""
    rows = _catalogue()
    ids = ",".join(sorted({r["gaia_dr3"] for r in rows}))
    g = {x["source_id"]: x for x in _gaia(
        "SELECT g.source_id, g.ra, g.dec, a.radius_gspphot, a.radius_gspphot_lower, a.radius_gspphot_upper "
        "FROM gaiadr3.gaia_source AS g LEFT JOIN gaiadr3.astrophysical_parameters AS a ON a.source_id = g.source_id "
        f"WHERE g.source_id IN ({ids})")}  # fmt: skip
    veb = {
        x["source_id"] for x in _gaia(f"SELECT source_id FROM gaiadr3.vari_eclipsing_binary WHERE source_id IN ({ids})")
    }
    kic_eb = _eb_kics()
    with open(f"{OUT}/recheck_outside.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(("koi", "culprit", "r", "r_lo", "r_hi", "gaia_eb", "kepler_eb", "simbad"))
        for r in rows:
            x = g[r["gaia_dr3"]]
            kic = r["culprit"].split("-")[1].lstrip("0") if r["culprit"].startswith("kic-") else ""
            q = ("SELECT main_id, otype, nbref FROM basic WHERE CONTAINS(POINT('ICRS', ra, dec), "
                 f"CIRCLE('ICRS', {x['ra']}, {x['dec']}, {2 / 3600})) = 1")  # fmt: skip
            sim = ";".join(f"{s['main_id']}|{s['otype']}|{s['nbref']}" for s in _tap(SIMBAD, query=q))
            time.sleep(0.3)
            bounds = (x["radius_gspphot"], x["radius_gspphot_lower"], x["radius_gspphot_upper"])
            w.writerow((r["koi"], r["culprit"], *bounds, r["gaia_dr3"] in veb, kic in kic_eb, sim))
            print(r["koi"], sim, flush=True)


def _covered(fn: str, *, period: float, t0: float, w: float) -> int:
    d = fits.open(fn)[1].data
    ok = np.isfinite(d["TIME"]) & np.isfinite(d["PSF_FLAT_FLUX"]) & (d["SAP_QUALITY"] == 0)
    t = d["TIME"][ok]
    ph = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    n = np.floor((t - t0 + 0.5 * period) / period).astype(int)[np.abs(ph) < 0.35 * w]
    return int((np.bincount(n - n.min()) >= MIN_IN).sum()) if n.size else 0


def _odd_even(fn: str, *, period: float, t0: float, w: float) -> float:
    d = fits.open(fn)[1].data
    ok = np.isfinite(d["TIME"]) & np.isfinite(d["PSF_FLAT_FLUX"]) & (d["SAP_QUALITY"] == 0)
    t, f = d["TIME"][ok], d["PSF_FLAT_FLUX"][ok]
    odd, even = (_depth(t, f=f, period=period, t0=t0, w=w, parity=p) for p in (1, 0))
    return float(abs(odd[0] - even[0]) / np.hypot(odd[1], even[1]))


def lcs() -> None:
    """Count covered eclipses on each culprit and score odd-even on SNR-7 neighbours of host-class controls."""
    rows = _catalogue()
    with open(f"{OUT}/controls300.json") as fh2:
        controls = json.load(fh2)
    nbs = []
    for c in controls:
        s = [x for x in c["srcs"] if "depth" in x]
        host = next((x for x in s if x["dist"] == 0), None)
        if host and host["snr"] >= 7 and host["depth"] > 0:  # null_checks.leak's selection of the 57
            nbs += [(c["koi"], x) for x in s if x["dist"] > 0 and x["snr"] >= 7]
    eph = _ephem([r["koi"] for r in rows] + [k for k, _ in nbs])
    os.makedirs("data/lcs", exist_ok=True)
    names = sorted({r["culprit"] for r in rows} | {s["fname"] for _, s in nbs})
    with ThreadPoolExecutor(8) as ex:
        files = dict(zip(names, ex.map(_fetch, names), strict=True))

    def args(k: str) -> dict:
        e = eph[k]
        return {"period": float(e["koi_period"]), "t0": float(e["koi_time0bk"]), "w": float(e["koi_duration"]) / 24}

    with open(f"{OUT}/recheck_lcs.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(("kind", "koi", "source", "eclipses", "odd_even_sigma"))
        for r in rows:
            fn = files[r["culprit"]][0]
            w.writerow(("culprit", r["koi"], r["culprit"], _covered(fn, **args(r["koi"])) if fn else "", ""))
        for k, s in nbs:
            fn = files[s["fname"]][0]
            w.writerow(("control_neighbour", k, s["fname"], "", f"{_odd_even(fn, **args(k)):.2f}" if fn else ""))
    for fn, new in files.values():
        if new and fn:
            os.remove(fn)
    print(f"culprits {len(rows)}, control neighbours {len(nbs)}")


def eclipses() -> None:
    """Recount covered eclipses per culprit into recheck_eclipses.tsv."""
    rows = _catalogue()
    eph = _ephem([r["koi"] for r in rows])
    with ThreadPoolExecutor(8) as ex:
        files = dict(zip([r["culprit"] for r in rows], ex.map(_fetch, [r["culprit"] for r in rows]), strict=True))
    with open(f"{OUT}/recheck_eclipses.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(("koi", "culprit", "eclipses"))
        for r in rows:
            e, fn = eph[r["koi"]], files[r["culprit"]][0]
            kw = {"period": float(e["koi_period"]), "t0": float(e["koi_time0bk"]), "w": float(e["koi_duration"]) / 24}
            w.writerow((r["koi"], r["culprit"], _covered(fn, **kw) if fn else ""))
    for fn, new in files.values():
        if new and fn:
            os.remove(fn)


def summary() -> None:
    """Print the newness, eclipse-count and control odd-even figures over the rows with neither flag."""
    cat = {r["koi"]: r for r in _catalogue()}
    firm = [k for k, r in cat.items() if r["flag_leak"] == r["flag_off_ephemeris"] == r["flag_contradicted"] == "0"]
    with open(f"{OUT}/recheck_outside.tsv") as fh:
        out = {r["koi"]: r for r in csv.DictReader(fh, delimiter="\t")}
    eb = _eb_kics()
    sim = {k for k in firm if "|EB*|" in out[k]["simbad"]}
    host = {k for k in firm if cat[k]["kepid"].lstrip("0") in eb}
    culp = {k for k in firm if cat[k]["culprit"].removeprefix("kic-").lstrip("0") in eb}
    print(f"firm {len(firm)}; culprit an EB in SIMBAD {len(sim)}, "
          f"of them in Gaia DR3's EB table "
          f"{sum(out[k]['gaia_eb'] == 'True' for k in sim)}; culprit in a Kepler EB catalogue {len(culp)}; "
          f"host in a Kepler EB catalogue {len(host)}; both {len(sim & host)}; "
          f"neither {len(set(firm) - sim - host)}")  # fmt: skip
    with open(f"{OUT}/recheck_lcs.tsv") as fh:
        lc = list(csv.DictReader(fh, delimiter="\t"))
    with open(f"{OUT}/recheck_eclipses.tsv") as fh:
        ec = csv.DictReader(fh, delimiter="\t")
        ecl = np.array([int(r["eclipses"]) for r in ec if r["koi"] in firm and r["eclipses"]])
    print(f"covered eclipses on {ecl.size} culprits: min {ecl.min()}, median {np.median(ecl):.0f}, "
          f"under 3 {(ecl < 3).sum()}, under 5 {(ecl < 5).sum()}, under 10 {(ecl < 10).sum()}")  # fmt: skip
    oe = np.array([float(r["odd_even_sigma"]) for r in lc if r["kind"] == "control_neighbour" and r["odd_even_sigma"]])
    print(f"odd-even on {oe.size} control neighbours: p95 {np.percentile(oe, 95):.2f}, p99 {np.percentile(oe, 99):.2f}, "
          f"max {oe.max():.2f}, above 3 {(oe > 3).sum()}, above 6.7 {(oe > 6.7).sum()}")  # fmt: skip
    num = {
        k: {c: float(cat[k][c] or "nan") for c in ("culprit_depth_ppm", "phase05_ppm", "odd_even_sigma")} for k in firm
    }
    deep = {k for k, v in num.items() if v["culprit_depth_ppm"] > 5e4}
    sec = {k for k, v in num.items() if v["phase05_ppm"] > 0.1 * v["culprit_depth_ppm"]}
    for line in (6.7, float(np.percentile(oe, 99))):
        unequal = {k for k, v in num.items() if v["odd_even_sigma"] > line}
        print(f"odd-even above {line:.2f}: {len(unequal)}; deep, unequal or secondary: {len(deep | unequal | sec)}")
    with open(f"{OUT}/recheck_eclipses.tsv") as fh:
        ecn = {r["koi"]: r["eclipses"] for r in csv.DictReader(fh, delimiter="\t")}
    for k in sorted(k for k in firm if cat[k]["planet_sized_vetting"] == "candidate"):
        r, lo, hi = (float(out[k][c]) for c in ("r", "r_lo", "r_hi"))
        rp = (float(cat[k]["culprit_depth_ppm"]) * 1e-6) ** 0.5 * 109.076  # Earth radii per solar radius
        print(
            f"{k} snr {cat[k]['culprit_snr']} eclipses {ecn[k]} R* {r:.3f} ({lo:.3f}-{hi:.3f})"
            f" Rp {rp * r:.1f} ({rp * lo:.1f}-{rp * hi:.1f})"
        )


BINS = ((0, 4), (4, 7), (7, 10), (10, 15), (15, 31))


def agree() -> None:
    """Print table agreement by separation and rival neighbour, and the leakage, depth, EB and overlap splits."""
    with open("out/census_all.jsonl") as fh:
        rec = {r["koi"]: r for r in map(json.loads, fh) if r["set"] == "fp"}
    with open("out/check-2026-10-29/dl/fpwg.csv") as fh:
        fpw = {r["kepoi_name"]: r for r in csv.DictReader(x for x in fh if not x.startswith("#"))}
    fp = {k: r["fpwg_comment"] for k, r in fpw.items()}

    def src(k: str, name: str) -> dict:
        return next(x for x in rec[k]["srcs"] if x["fname"] == name)

    def rival(k: str, name: str) -> bool:
        return any(x["fname"] != name and x.get("snr", 0) >= 7 for x in rec[k]["srcs"][1:])

    tested = []  # (koi, census culprit, agrees) where the table's star is in the census's list with a fold
    with open("out/census_all_xmatch.txt") as fh:
        for line in fh.read().splitlines()[1:]:
            f = [x.strip() for x in line.split("|")]
            if len(f) <= 7:
                continue
            if f[7].startswith("same"):
                tested.append((f[0], f[1], True))
            elif f[7].startswith("different") and "unobserved" not in fp[f[0]]:
                ids = {int(m) for m in re.findall(r"\d{6,9}", f[7])}
                folded = {
                    int(x["fname"][4:]) for x in rec[f[0]]["srcs"] if x["fname"].startswith("kic-") and "snr" in x
                }
                if ids & folded:
                    tested.append((f[0], f[1], False))
    cat = [r for r in _catalogue() if r["flag_leak"] == r["flag_off_ephemeris"] == r["flag_contradicted"] == "0"]
    print(f"table-named culprits the census could test: {len(tested)}, same star {sum(t[2] for t in tested)}")
    with open("out/census_all_xmatch.txt") as fh:
        basis = {
            f[0]: f[7] for line in fh.read().splitlines()[1:] if len(f := [x.strip() for x in line.split("|")]) > 7
        }
    by_comment = [t for t in tested if "comment" in basis[t[0]]]
    print(
        f"  named in a comment: {len(by_comment)}, same star {sum(t[2] for t in by_comment)}; ephemeris flag only:"
        f" {len(tested) - len(by_comment)}, same {sum(t[2] for t in tested) - sum(t[2] for t in by_comment)}"
    )
    for k, n in ((x, len(by_comment)) for x in (sum(t[2] for t in by_comment),)):
        z, p = 1.96, k / n
        mid, half = (
            (p + z * z / (2 * n)) / (1 + z * z / n),
            z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n),
        )
        print(f"  comment-named agreement {k}/{n}, Wilson 95% {100 * (mid - half):.0f}-{100 * (mid + half):.0f}%")

    def tie(k: str, name: str) -> bool:
        own = src(k, name).get("snr", 0)
        return any(x["fname"] != name and x.get("snr", 0) >= max(7, own * 2 / 3) for x in rec[k]["srcs"][1:])

    for lab, fn in (("with a rival at SNR 7", rival), ("near-tie, rival at 2/3 of culprit SNR", tie)):
        t = [x for x in by_comment if fn(x[0], x[1])]
        e = [x for x in tested if fn(x[0], x[1]) and x not in by_comment]
        print(f"  comment-named {lab}: {len(t) - sum(x[2] for x in t)} wrong of {len(t)}; "
              f"ephemeris-flag {lab}: {len(e) - sum(x[2] for x in e)} wrong of {len(e)}")  # fmt: skip
    with open("out/dicentroid.tsv") as fh:
        di = {r["koi"]: r for r in csv.DictReader(fh, delimiter="\t")}
    measured = {
        "unnamed": corrected()[4],
        "calibrators": [k for k, r in di.items() if r["class"] == "same" and r["nearest"] not in ("", "nan", "-")],
    }
    for name, kois in measured.items():
        band = [k for k in kois if 4 <= src(k, di[k]["culprit"])["dist"] < 15]
        hit = sum(di[k]["nearest"] == di[k]["culprit"] for k in band)
        print(f"  centroid nearest at 4-15 arcsec, {name}: {hit}/{len(band)} ({100 * hit / len(band):.1f}%)")
    for lo, hi in BINS:
        t = [x for x in tested if lo <= src(x[0], x[1])["dist"] < hi]
        n = sum(lo <= float(r["sep_arcsec"]) < hi for r in cat)
        print(f"  {lo}-{hi} arcsec: tested {sum(x[2] for x in t)}/{len(t)} agree; new culprits {n}")
    for has in (True, False):
        t = [x for x in tested if rival(x[0], x[1]) == has]
        n = sum(rival(r["koi"], r["culprit"]) == has for r in cat)
        print(f"  rival neighbour at SNR 7 {has}: tested {sum(x[2] for x in t)}/{len(t)} agree; new culprits {n}")
    nodip = [r["koi"] for r in cat if (rec[r["koi"]]["srcs"][0].get("depth") or 0) <= 0]
    print(f"firm culprits passing leakage only because the host shows no dip: {len(nodip)}")
    below = [r for r in cat if float(r["culprit_depth_ppm"]) < float(r["koi_depth_ppm"])]
    print(f"culprit shallower than the KOI: {len(below)}; within 2.3 arcsec "
          f"{sum(float(r['sep_arcsec']) <= 2.3 for r in below)}; beyond: "
          + " ".join(f"{r['koi']}:{r['sep_arcsec']}:{r['culprit_depth_ppm']}/{r['koi_depth_ppm']}"
                     for r in below if float(r["sep_arcsec"]) > 2.3))  # fmt: skip
    with open(f"{OUT}/recheck_outside.tsv") as fh:
        out = {r["koi"]: r for r in csv.DictReader(fh, delimiter="\t")}
    gaia_only = [r["koi"] for r in cat if out[r["koi"]]["gaia_eb"] == "True" and "|EB*|" not in out[r["koi"]]["simbad"]]
    print(f"culprits in Gaia DR3's EB table but not typed EB by SIMBAD: {len(gaia_only)}")
    cand = [r for r in cat if r["planet_sized_vetting"] == "candidate"]
    deep = [r["koi"] for r in cand if float(r["culprit_depth_ppm"]) > 5e4]
    sec = [r["koi"] for r in cand if float(r["phase05_ppm"] or "nan") > 0.1 * float(r["culprit_depth_ppm"])]
    print(f"planet-like signals deeper than 5%: {deep}; phase-0.5 dip above a tenth: {sec}")
    inval = {k for k, r in fpw.items() if r["fpwg_offst_inval"] == "1"}
    print(
        f"firm culprits whose certified row flags the centroid offset invalid: {sorted(inval & {r['koi'] for r in cat})}"
    )
    by_culprit: dict[str, list[str]] = {}
    with open("out/census_all_classify.txt") as fh:
        for line in fh:
            if m := re.match(r"fp\s+(\S+)\s+P=\s*(\S+) .*-> neighbour nb (\S+)", line):
                by_culprit.setdefault(m[3], []).append(f"{m[1]}:{m[2]}")
    print(f"neighbours blamed for more than one KOI: {[(c, v) for c, v in by_culprit.items() if len(v) > 1]}")
    res = np.array([float(r["centroid_to_culprit_arcsec"]) for r in cat])
    print(
        f"culprit to centroid: median {np.median(res):.2f}, max {res.max():.2f}, over 2 {(res > 2).sum()}, "
        f"over 4 {(res > 4).sum()} arcsec"
    )


def doubts() -> None:
    """Print the SIMBAD matches that may be the host's own entry, the radius-gated depth cut and Table 3's rivals."""
    cat = {
        r["koi"]: r for r in _catalogue() if r["flag_leak"] == r["flag_off_ephemeris"] == r["flag_contradicted"] == "0"
    }
    with open(f"{OUT}/recheck_outside.tsv") as fh:
        out = {r["koi"]: r for r in csv.DictReader(fh, delimiter="\t")}
    with open(f"{OUT}/census_all.jsonl") as fh:
        srcs = {r["koi"]: r["srcs"] for r in map(json.loads, fh) if r["koi"] in cat}
    sim = {k for k in cat if "|EB*|" in out[k]["simbad"]}
    close = {k for k in sim if float(cat[k]["sep_arcsec"]) < 2}
    print(f"SIMBAD EB {len(sim)}, culprit within 2 arcsec of the host {len(close)}: {sorted(close)}")
    deep = {k for k in cat if float(cat[k]["culprit_depth_ppm"]) > 5e4}
    big = {k for k in deep if out[k]["r"] not in ("", "--") and float(out[k]["r"]) > 0.5}
    print(f"deeper than 5%: {len(deep)}, of them Gaia radius above 0.5 Rsun {len(big)}")
    num = {
        k: {c: float(cat[k][c] or "nan") for c in ("culprit_depth_ppm", "phase05_ppm", "odd_even_sigma")} for k in cat
    }
    sec = {k for k, v in num.items() if v["phase05_ppm"] > 0.1 * v["culprit_depth_ppm"]}
    unequal = {k for k, v in num.items() if v["odd_even_sigma"] > 6.7}
    print(f"binary signature with the depth cut radius-gated: {len(big | sec | unequal)}; without depth: "
          f"{len(sec | unequal)}")  # fmt: skip
    for k in sorted(k for k, r in cat.items() if r["planet_sized_vetting"] == "candidate"):
        rival = max((x["snr"] for x in srcs[k] if x["dist"] > 0 and "snr" in x
                     and x["gaia"].split()[-1] != cat[k]["gaia_dr3"]), default=0.0)  # fmt: skip
        snr = float(cat[k]["culprit_snr"])
        print(f"{k} culprit snr {snr:.0f} rival {rival:.0f} ratio {snr / rival if rival else float('inf'):.2f} "
              f"centroid {float(cat[k]['centroid_to_culprit_arcsec']):.2f} host snr "
              f"{next((x.get('snr', 0) for x in srcs[k] if x['dist'] == 0), 0):.1f}")  # fmt: skip


def fpp() -> None:
    """Print each planet-like culprit's last TRICERATOPS FPP: the converged pooled value, else the first run's."""
    last: dict[str, str] = {}
    with open(f"{OUT}/fpp_2026-11-14.txt") as fh:
        for line in fh:
            if m := re.match(r"\s+(K\d+\.\d+) \S+ FPP (\S+) (.+)$", line):
                last[m[1]] = f"{float(m[2]):.2g} {m[3].strip()} (first run)"
    with open(f"{OUT}/fpp_converge_read.txt") as fh:
        for line in fh:
            if m := re.match(r"(K\d+\.\d+): .* FPP (\S+) .*-> (.+)$", line):
                last[m[1]] = f"{float(m[2]):.2g} {m[3].strip()} (converged)"
    cat = [r for r in _catalogue() if r["flag_leak"] == r["flag_off_ephemeris"] == r["flag_contradicted"] == "0"]
    cand = sorted(r["koi"] for r in cat if r["planet_sized_vetting"] == "candidate")
    calls = [last.get(k, "none") for k in cand]
    for k, c in zip(cand, calls, strict=True):
        print(f"{k} {c}")
    kinds = ("validated", "likely planet", "likely false positive", "unresolved", "none")
    print(f"of {len(cand)}: " + ", ".join(f"{w} {sum(w in c for c in calls)}" for w in kinds))


def filtered() -> None:
    """Print comment-named agreement after the centroid filter, counting unmeasured and UKIRT-numbered parents."""
    with open("out/census_all.jsonl") as fh:
        rec = {r["koi"]: r for r in map(json.loads, fh) if r["set"] == "fp"}
    with open("out/check-2026-10-29/dl/fpwg.csv") as fh:
        rows = csv.DictReader(x for x in fh if not x.startswith("#"))
        fp = {r["kepoi_name"]: r["fpwg_comment"] for r in rows}
    with open("out/dicentroid.tsv") as fh:
        di = {r["koi"]: r for r in csv.DictReader(fh, delimiter="\t")}
    tally: dict[tuple[str, str], int] = {}
    with open("out/census_all_xmatch.txt") as fh:
        for line in fh.read().splitlines()[1:]:
            f = [x.strip() for x in line.split("|")]
            if len(f) <= 7 or "comment" not in f[7] or not f[7].startswith(("same", "different")):
                continue
            k, cat = f[0], "same"
            if f[7].startswith("different"):
                ids = {int(m) for m in re.findall(r"\d{6,9}", f[7])}
                kic = {int(x["fname"][4:]): "snr" in x for x in rec[k]["srcs"] if x["fname"].startswith("kic-")}
                if any(i >= 13_000_000 for i in ids):  # UKIRT-era Kepler IDs; no Gaia link here
                    cat = "ukirt"
                elif "unobserved" in fp[k]:
                    cat = "parent unobserved"
                else:
                    cat = "wrong, parent folded" if any(kic.get(i) for i in ids) else "parent not folded or not listed"
            d = di.get(k)
            near = "no centroid" if d is None or d["nearest"] in ("", "nan", "-") else str(d["culprit"] == d["nearest"])
            tally[cat, near] = tally.get((cat, near), 0) + 1
            if cat != "same" and near == "True":
                print(f"  passes centroid: {k} {cat}, census culprit {f[1]}")
    for (cat, near), n in sorted(tally.items()):
        print(f"{cat:32} nearest centroid {near:12} {n}")


def trace() -> None:
    """Print the controls' leaked-depth medians by separation and the culprits outside their flux-ratio range."""
    ratios, flux = {b: [] for b in ((0, 5), (5, 7), (7, 10))}, []
    with open("out/controls300.json") as fh:
        for r in json.load(fh):
            s = [x for x in r["srcs"] if "depth" in x]
            host = next((x for x in s if x["dist"] == 0), None)
            if not host or host["snr"] < 7 or host["depth"] <= 0:
                continue
            for x in s:
                if x["dist"] > 0:
                    for lo, hi in ratios:
                        if lo <= x["dist"] < hi:
                            ratios[lo, hi].append(x["depth"] / host["depth"])
                    if x["snr"] >= 7 and x.get("flux", 0) > 0 and host.get("flux", 0) > 0:
                        flux.append(x["flux"] / host["flux"])
    for b, v in ratios.items():
        print(f"control neighbours at {b[0]}-{b[1]} arcsec: median depth ratio {np.median(v):.2f} of {len(v)}")
    lo, hi = min(flux), max(flux)
    print(f"flux ratio of the {len(flux)} SNR-7 control neighbours: {lo:.3f}-{hi:.2f}")
    with open("out/census_all.jsonl") as fh:
        rec = {r["koi"]: r for r in map(json.loads, fh)}
    cat = [r for r in _catalogue() if r["flag_leak"] == r["flag_off_ephemeris"] == r["flag_contradicted"] == "0"]
    out = 0
    for r in cat:
        s = rec[r["koi"]]["srcs"]
        host, c = s[0], next(x for x in s if x["fname"] == r["culprit"])
        f = c.get("flux", 0) / host["flux"] if host.get("flux", 0) > 0 else np.inf
        out += not lo <= f <= hi
    print(f"catalogue culprits outside that range: {out} of {len(cat)}")


if __name__ == "__main__":
    fns = {
        "outside": outside,
        "lcs": lcs,
        "eclipses": eclipses,
        "summary": summary,
        "agree": agree,
        "doubts": doubts,
        "fpp": fpp,
        "filtered": filtered,
        "trace": trace,
    }
    fns[sys.argv[1]]()
