"""Erratum recount of the census's new culprits: certified-table comments re-read with an id pattern that also matches
ids glued to "KIC" (the old pattern's word boundary missed "KIC6606661"), and the difference-image rule applied as
frozen (unnamed rate more than 15 points from the calibrators' keeps only culprits nearest the centroid).
Reads out/census_all_xmatch.txt, out/dicentroid.tsv and check-2026-10-29/dl/fpwg.csv; takes no arguments."""

import csv
import re

ID = re.compile(r"(?<!\d)(\d{6,9})(?!\d)")


def corrected() -> tuple[list, list, list, list, list, list]:
    """Return the unnamed, already-named, other-named, still-unnamed, centroid-measured and nearest KOI lists."""
    fp = {
        r["kepoi_name"]: r["fpwg_comment"]
        for r in csv.DictReader(x for x in open("out/check-2026-10-29/dl/fpwg.csv") if not x.startswith("#"))
    }
    di = {r["koi"]: r for r in csv.DictReader(open("out/dicentroid.tsv"), delimiter="\t")}
    unnamed = []
    for line in open("out/census_all_xmatch.txt").read().splitlines()[1:]:
        f = [x.strip() for x in line.split("|")]
        if len(f) > 7 and f[7].startswith("none") and f[0] != "K03006.01":
            unnamed.append((f[0], f[1]))
    named_same, named_diff, kept = [], [], []
    for koi, cul in unnamed:
        ids = {int(m) for m in ID.findall(fp.get(koi, ""))}
        cid = int(cul.split("-")[-1]) if cul.startswith("kic-") else None
        if ids and cid in ids:
            named_same.append(koi)
        elif ids:
            named_diff.append((koi, sorted(ids), cul))
        else:
            kept.append(koi)
    measured = [k for k in kept if di.get(k, {}).get("nearest", "") not in ("", "nan", "-")]
    nearest = [k for k in measured if di[k]["nearest"] == di[k]["culprit"]]
    return unnamed, named_same, named_diff, kept, measured, nearest


def main() -> None:
    """Print the corrected count and the rows it moves."""
    unnamed, named_same, named_diff, kept, measured, nearest = corrected()
    print(f"unnamed census culprits {len(unnamed)}")
    print(f"comment names the census culprit (already named): {len(named_same)} {named_same}")
    print(f"comment names another id: {len(named_diff)}")
    for r in named_diff:
        print("  ", *r)
    print(f"still unnamed: {len(kept)}; difference-image measured {len(measured)}, culprit nearest {len(nearest)}")
    print(f"corrected count (unnamed and nearest the centroid): {len(nearest)}")


if __name__ == "__main__":
    main()
