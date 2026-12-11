"""Write the census catalogue (erratum_recount's 304, flagged by null_checks' two reads) to out/catalogue.csv and print
the summary numbers paper.md quotes, with the vetting candidates among the firm culprits as the follow-up table. A
candidate whose culprit the census also blames for a KOI at a period in no whole-number ratio is set aside (post hoc,
2026-11-30 cold read): one star showing two unrelated signals points to host light absorbed by the PSF fit."""

import csv
import json
import re
import statistics

from culprit_census.census.erratum_recount import corrected

# Culprits set aside as contradicted, from other logs: depth below the KOI's beyond PSF sharing (recheck_agree.log) and
# too faint to make the KOI's depth (depth-consistency check); a nominal SNR under 7 x 1.8 is under 7 in real noise.
DOUBT_DEPTH = {"K03738.01", "K05914.01"}
DOUBT_FAINT = {"K00798.01", "K01673.01", "K07899.01"}
REAL_SNR = 7 * 1.8
NEAR_TIE = 1.5  # culprit over rival SNR below this: the calibrators' five errors all had a rival at SNR 7
FAR_CENTROID = 3.0  # arcsec from the difference-image centroid
DEEP = 50000  # ppm: a 5% eclipse marks a binary on a star above about 0.5 Rsun; the one deep candidate's is 0.59
OE_LINE = 6.7  # the confirmed planets' 99th-percentile odd-even difference, in sigma (probe.md, 4 November)


def _flags(path: str) -> set[str]:
    with open(path) as fh:
        text = fh.read().split("corrected census")[1].split("\n")[0]
    return set(re.findall(r"K\d{5}\.\d{2}", text))


def _unrelated() -> set[str]:
    by: dict[str, list[tuple[str, float]]] = {}
    with open("out/census_all_classify.txt") as fh:
        for line in fh:
            if m := re.match(r"fp\s+(\S+)\s+P=\s*(\S+) .*-> neighbour nb (\S+)", line):
                by.setdefault(m[3], []).append((m[1], float(m[2])))
    out = set()
    for kois in by.values():
        for k, p in kois:
            ratios = [max(p, q) / min(p, q) for j, q in kois if j != k]
            if any(abs(r - round(r)) > 0.01 for r in ratios):
                out.add(k)
    return out


def _siblings() -> set[str]:
    cls, cul = {}, {}
    with open("out/census_all_xmatch.txt") as fh:
        for line in list(fh)[1:]:
            f = [x.strip() for x in line.split("|")]
            if len(f) < 8:  # the file ends with summary lines
                continue
            cls[f[0]], cul[f[0]] = f[7].split(":")[0], f[1]
    with open("out/census_all.jsonl") as fh:
        period = {r["koi"]: r["P"] for r in map(json.loads, fh)}
    out = set()
    for k, c in cul.items():
        for j, d in cul.items():
            q = max(period[k], period[j]) / min(period[k], period[j])
            if j != k and d == c and cls[j] in ("flag only", "different") and abs(q - round(q)) < 0.01:
                out.add(k)
    return out


def main() -> None:
    """Write the catalogue and print its summary."""
    firm = corrected()[5]
    leak, phase = _flags("out/null_leak_2026-11-19.txt"), _flags("out/null_phase_2026-11-19.txt")
    with open("out/census_all.jsonl") as fh2:
        srcs = {r["koi"]: r for r in map(json.loads, fh2)}
    with open("out/census_all_vet.tsv") as fh2:
        vet = {r["koi"]: r for r in csv.DictReader(fh2, delimiter="\t")}
    with open("out/dicentroid.tsv") as fh2:
        di = {r["koi"]: r for r in csv.DictReader(fh2, delimiter="\t")}
    verdict = {}
    with open("out/vetting_2026-11-13.txt") as fh2:
        for line in fh2:
            if "->" in line:
                verdict[line.split()[0]] = (
                    line.split("->")[1].strip(),
                    line.split("->")[0].split(maxsplit=2)[2].strip(),
                )
    unrelated, siblings = _unrelated(), _siblings()
    with open("out/dilution_prf_score.txt") as fh2:
        above = {
            m[1] for line in fh2
            if (m := re.match(r"(K\S+) \S+ predicted/catalogue (\S+) out", line)) and float(m[2]) > 1
        }  # fmt: skip
    with open("out/check-2026-10-29/dl/fpwg.csv") as fh2:
        fpw = {r["kepoi_name"]: r for r in csv.DictReader(x for x in fh2 if not x.startswith("#"))}
    for k in DOUBT_FAINT & verdict.keys():
        if verdict[k][0] == "candidate":
            verdict[k] = ("culprit too faint for the KOI depth", verdict[k][1])
    for k in siblings & verdict.keys():
        if verdict[k][0] == "candidate":
            verdict[k] = ("a sibling KOI is attributed elsewhere", verdict[k][1])
    for k in unrelated & verdict.keys():
        if verdict[k][0] == "candidate":
            verdict[k] = ("culprit has an unrelated second period", verdict[k][1])
    rows = []
    for k in firm:
        v = vet[k]
        c = next(x for x in srcs[k]["srcs"] if x["fname"] == v["culprit"])
        rival = max((x["snr"] for x in srcs[k]["srcs"] if x["dist"] > 0 and "snr" in x and x is not c), default=0.0)
        tie = rival >= 7 and c["snr"] / rival < NEAR_TIE
        far = float(di[k]["culprit_res"]) > FAR_CENTROID
        if (tie or far) and verdict.get(k, ("",))[0] == "candidate":
            verdict[k] = ("rival near-tie or culprit far from the centroid", verdict[k][1])
        weak = c["snr"] < REAL_SNR or fpw[k]["fpwg_offst_inval"] == "1"
        binary = c["depth"] > DEEP or c["sec"] > 0.1 * c["depth"]
        if (weak or binary) and verdict.get(k, ("",))[0] == "candidate":
            verdict[k] = ("weak signal or binary signature", verdict[k][1])
        rows.append({"koi": k, "kepid": srcs[k]["kepid"], "culprit": v["culprit"], "gaia_dr3": c["gaia"].split()[-1],
                     "sep_arcsec": round(c["dist"], 1), "period_d": srcs[k]["P"], "koi_depth_ppm": srcs[k]["koi_depth"],
                     "culprit_depth_ppm": round(c["depth"]), "culprit_snr": round(c["snr"], 1),
                     "phase05_ppm": round(c["sec"]), "odd_even_sigma": v["odd_even_sigma"],
                     "centroid_to_culprit_arcsec": di[k]["culprit_res"],
                     "flag_leak": int(k in leak), "flag_off_ephemeris": int(k in phase),
                     "flag_contradicted": int(k in DOUBT_DEPTH | DOUBT_FAINT | siblings),
                     "planet_sized_vetting": verdict.get(k, ("", ""))[0],
                     "doubt": ";".join(d for d, hit in (("within 4 arcsec", round(c["dist"], 1) < 4),
                                                         ("offset flagged invalid", fpw[k]["fpwg_offst_inval"] == "1"),
                                                         ("depth", k in DOUBT_DEPTH), ("too faint", k in DOUBT_FAINT),
                                                         ("deeper than the calibrators predict", k in above),
                                                         ("nominal SNR under 12.6", c["snr"] < REAL_SNR),
                                                         ("unrelated second period", k in unrelated),
                                                         ("rival neighbour near-tie", tie),
                                                         ("far from the centroid", far),
                                                         ("sibling elsewhere", k in siblings)) if hit)})  # fmt: skip
    with open("out/catalogue.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if not (r["flag_leak"] or r["flag_off_ephemeris"] or r["flag_contradicted"])]
    seps = [float(r["sep_arcsec"]) for r in ok]
    depth = [(float(r["culprit_depth_ppm"]), float(r["phase05_ppm"])) for r in ok]
    oe = [float(r["odd_even_sigma"]) for r in ok if r["odd_even_sigma"] not in ("", "nan")]
    kic = sum(str(r["culprit"]).startswith("kic-") for r in ok)
    bad = sorted(str(r["koi"]) for r in rows if r["flag_contradicted"])
    print(f"catalogue {len(rows)}; flagged leak {len(leak)} off-ephemeris {len(phase)}; firm {len(ok)}")
    print(f"set aside as contradicted (depth, too faint, sibling attributed elsewhere): {len(bad)} {' '.join(bad)}")
    print(f"firm: KIC {kic}, Gaia-only {len(ok) - kic}")
    doubts = [str(r["doubt"]) for r in ok if r["doubt"]]
    print(f"firm with a doubt flag {len(doubts)}, none {len(ok) - len(doubts)}")
    for d in (
        "within 4 arcsec",
        "offset flagged invalid",
        "depth",
        "too faint",
        "calibrators predict",
        "nominal SNR under 12.6",
        "unrelated",
        "near-tie",
        "from the centroid",
        "sibling",
    ):
        print(f"  {d}: {sum(d in x for x in doubts)}")
    unmeasured = sum(any(x.get("short") for x in srcs[r["koi"]]["srcs"] if x["dist"] > 0) for r in ok)
    print(f"firm KOIs with a listed neighbour too short to fold: {unmeasured}")
    print(f"firm separations {min(seps)}-{max(seps)} arcsec, median {statistics.median(seps)}")
    print(f"firm primary depth > 50,000 ppm: {sum(d > 50000 for d, _ in depth)}")
    print(f"firm phase-0.5 dip > a tenth of the primary: {sum(sec > 0.1 * d for d, sec in depth)}")
    print(f"firm odd-even measured {len(oe)}, above {OE_LINE} sigma {sum(x > OE_LINE for x in oe)}")
    firm_kois = {r["koi"] for r in ok}
    with open("out/dilution_prf_score.txt") as fh2:
        band = {
            m[1]: float(m[2]) for line in fh2
            if (m := re.match(r"(K\S+) \S+ predicted/catalogue (\S+) ", line)) and m[1] in firm_kois
        }  # fmt: skip
    inside = sum(k not in above and v >= 0.04 for k, v in band.items())
    print(f"firm diluted depth inside the calibrators' band {inside}, above {len(above & firm_kois)}, of {len(band)}")
    with open("out/comment_audit_2026-11-29.tsv") as fh2:
        audit = [r for r in csv.DictReader(fh2, delimiter="\t") if r["koi"] in firm_kois]
    pointed = sum(r["code"] == "one star by magnitude or position" for r in audit)
    print(
        f"firm KOIs with a free-text comment audited {len(audit)}, pointing to one star by magnitude or position {pointed}"
    )
    print("firm vetting candidates (follow-up table):")
    for r in ok:
        if r["planet_sized_vetting"] == "candidate":
            print(f"  {r['koi']} {r['culprit']} {verdict[str(r['koi'])][1]}")


if __name__ == "__main__":
    main()
