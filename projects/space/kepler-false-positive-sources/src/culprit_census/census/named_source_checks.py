"""Referee round 7 checks of the 288 firm culprits against sources named elsewhere: sky positions of the KIC entries
Abdul-Masih et al. (2016) name, Bienias et al. (2021)'s background binaries, and certified comments whose digits are
not a star's number. Takes no arguments."""

import csv
import json
import re

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits

FLAGS = ("flag_leak", "flag_off_ephemeris", "flag_contradicted")
NOT_A_NAME = {"K01994.01": "415163 is a depth in ppm", "K08168.01": "the comment rules 8766222 out"}
RELAY = {"K04767.01": {5802285}}  # the comment calls this star another victim of the parent, KIC 8737462


def _firm() -> dict[str, dict]:
    with open("out/catalogue.csv", newline="") as fh:
        return {r["koi"]: r for r in csv.DictReader(fh) if all(r[f] == "0" for f in FLAGS)}


def _neighbours() -> tuple[np.ndarray, SkyCoord]:
    # gaia_designation reads "Gaia DR3 <id>"
    d = fits.getdata("dl/data/kois-nns.fits")
    gaia = np.array([str(g).split()[-1] for g in d["gaia_designation"]])
    return gaia, SkyCoord(d["ra"], d["dec"], unit="deg")


def positions(*, firm: dict[str, dict], gaia: np.ndarray, sky: SkyCoord) -> None:
    """Print, for each KIC entry named instead of the culprit, the nearest Gaia source and the culprit's distance."""
    with open("dl/kic/kic_named_sources.csv", newline="") as fh:
        rows = [r for r in csv.reader(fh) if r and r[0].isdigit()]
    kic = {int(r[0]): SkyCoord(r[1], r[2], unit=("hourangle", "deg")) for r in rows}
    with open("out/abdul_masih_2026-11-30.txt") as fh:
        named = re.findall(r"(K\d{5}\.\d\d) culprit .*; Abdul-Masih KIC (\d+)", fh.read())
    print(f"KIC entries named instead of the census culprit: {len(named)}")
    for koi, num in named:
        culprit = firm[koi]["gaia_dr3"]
        sep = kic[int(num)].separation(sky).arcsec
        i = int(np.argmin(sep))
        same = "the culprit itself" if gaia[i] == culprit else f"Gaia DR3 {gaia[i]}"
        print(f'  {koi} KIC {num}: nearest source {sep[i]:.2f}", {same}; culprit {sep[gaia == culprit].min():.2f}"')


def background_binaries(*, firm: dict[str, dict]) -> None:
    """Print which firm culprits Bienias et al. (2021) list as a candidate source of a background binary."""
    with open("out/bs2021_EDR3_upload_list.csv", encoding="utf-8-sig") as fh:
        ids = set(re.findall(r"Gaia EDR3 (\d+)", fh.read()))
    hit = [k for k, r in firm.items() if r["gaia_dr3"] in ids]
    print(f"Bienias et al. 2021: {len(ids)} Gaia sources; firm culprits among them {len(hit)} {hit}")


def comments() -> None:
    """Print agreement with certified comments that name a star, without the two whose digits name none."""
    with open("out/census_all.jsonl") as fh:
        rec = {r["koi"]: r for r in map(json.loads, fh) if r["set"] == "fp"}
    with open("out/dicentroid.tsv") as fh:
        di = {r["koi"]: r for r in csv.DictReader(fh, delimiter="\t")}
    same, wrong, unmeasured = [], [], []
    with open("out/census_all_xmatch.txt") as fh:
        rows = [[x.strip() for x in line.split("|")] for line in fh.read().splitlines()[1:]]
    for f in rows:
        if len(f) <= 7 or "comment" not in f[7] or not f[7].startswith(("same", "different")):
            continue
        ids = {int(m) for m in re.findall(r"\d{6,9}", f[7])} - RELAY.get(f[0], set())
        if f[7].startswith("same"):
            same.append(f[0])
        elif not any(i >= 13_000_000 for i in ids) and f[0] not in NOT_A_NAME:  # UKIRT-era Kepler ids start there
            folded = {int(x["fname"][4:]) for x in rec[f[0]]["srcs"] if x["fname"].startswith("kic-") and "snr" in x}
            (wrong if ids & folded else unmeasured).append(f[0])
    out = [k for k in unmeasured if di.get(k, {}).get("nearest") != di.get(k, {}).get("culprit")]
    n = len(same) + len(wrong)
    print(f"dropped, not a star's number: {NOT_A_NAME}")
    print(f"named star folded: {len(same)} of {n} agree; named star not measured: {len(unmeasured)} {unmeasured}")
    print(f"together {len(same)} of {n + len(unmeasured)}; centroid check removes {len(out)} of {len(unmeasured)}")


def main() -> None:
    """Print the three checks."""
    firm = _firm()
    gaia, sky = _neighbours()
    print(f"firm culprits {len(firm)}")
    positions(firm=firm, gaia=gaia, sky=sky)
    background_binaries(firm=firm)
    comments()


if __name__ == "__main__":
    main()
