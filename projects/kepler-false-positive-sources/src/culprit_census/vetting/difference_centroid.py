"""Difference-image check: is the census culprit the listed source nearest Kepler's difference-image centroid? The
centroid is the host's KIC position plus the archive's koi_dikco offsets (difference image minus KIC, arcsec on the
sky); each class of census_all_xmatch.txt is tallied.
Arguments: XMATCH NNS_FITS DICCO_CSV OUT_TSV"""

import csv
import math
import sys
from collections import Counter, defaultdict

from astropy.table import Table

SET_ASIDE = {"K03006.01"}  # the culprit set aside for a KOI parent beyond 30 arcsec


def offset(ra0: float, *, dec0: float, ra: float, dec: float) -> tuple[float, float]:
    """Return (east, north) arcsec of (ra, dec) from (ra0, dec0) on the tangent plane."""
    return (ra - ra0) * math.cos(math.radians(dec0)) * 3600, (dec - dec0) * 3600


def main() -> None:
    """Write each crossmatched KOI's difference-image centroid offset from its culprit source."""
    xmatch, nns_path, dicco, out = sys.argv[1:5]
    rows = []
    with open(xmatch) as fh:
        for line in fh.read().splitlines()[1:]:
            f = [x.strip() for x in line.split("|")]
            if len(f) >= 8 and f[0].startswith("K"):
                rows.append((f[0], f[1], f[7].split(":")[0]))
    srcs = defaultdict(list)
    for r in Table.read(nns_path):
        srcs[int(r["nn_koi"])].append((str(r["fname"]).strip(), float(r["ra"]), float(r["dec"])))
    with open(dicco) as fh:
        di = {r["kepoi_name"]: r for r in csv.DictReader(fh)}
    tally: dict[str, Counter] = defaultdict(Counter)
    with open(out, "w") as f:
        f.write("koi\tclass\tculprit\tnearest\tculprit_res\tnearest_res\tdi_from_host\n")
        for koi, culprit, cls in rows:
            if koi in SET_ASIDE:
                continue
            d = di.get(koi, {})
            if not d.get("koi_dikco_mra") or not d.get("koi_dikco_mdec"):
                tally[cls]["no centroid"] += 1
                continue
            ra0, dec0 = float(d["ra"]), float(d["dec"])
            pos = (float(d["koi_dikco_mra"]), float(d["koi_dikco_mdec"]))
            near = []
            for fname, ra, dec in srcs[int(d["kepid"])]:
                e, n = offset(ra0, dec0=dec0, ra=ra, dec=dec)
                near.append((math.hypot(e - pos[0], n - pos[1]), fname))
            near.sort()
            res = {name: r for r, name in near}
            if culprit not in res:
                tally[cls]["culprit not listed"] += 1
                continue
            hit = near[0][1] == culprit
            tally[cls]["nearest" if hit else "other nearer"] += 1
            f.write(
                f"{koi}\t{cls}\t{culprit}\t{near[0][1]}\t{res[culprit]:.2f}\t{near[0][0]:.2f}\t{math.hypot(*pos):.2f}\n"
            )
    for cls in ("same", "different", "flag only", "none"):
        t = tally[cls]
        n = t["nearest"] + t["other nearer"]
        rate = f"{t['nearest'] / n:.1%}" if n else "-"
        print(
            f"{cls}: culprit nearest {t['nearest']} of {n} measured ({rate}); "
            + ", ".join(f"{k} {v}" for k, v in t.items())
        )


if __name__ == "__main__":
    main()
