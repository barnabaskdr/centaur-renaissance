"""Check the unnamed neighbour culprits against Kepler eclipsing binaries, applying koi_parents' period and epoch rule.
Reports binaries 30-120 arcsec from the host (the culprit may be a parent's echo) and culprit stars that are binaries.
Arguments: CLASSIFY_TXT UNNAMED_TXT CUMULATIVE_CSV EB_TSV"""

import csv
import sys

from culprit_census.vetting.koi_parents import LINE, RADIUS_ARCSEC, _epoch_ok, _ratio, _sep

BKJD_OFFSET = 54833.0


def _ebs(path: str) -> list[dict]:
    with open(path) as fh:
        rows = [line.rstrip("\n").split("\t") for line in fh if line.strip() and not line.startswith("#")]
    out = []
    for kic, per, t0, _morph, ra, dec in rows[3:]:
        if t0.strip():
            koi_shape = {"koi_period": per, "koi_time0bk": float(t0) - BKJD_OFFSET, "ra": ra, "dec": dec}
            out.append(koi_shape | {"kic": int(kic)})
    return out


def main() -> None:
    """Print each hit, then the tallies."""
    cls_path, unnamed_path, cum_path, eb_path = sys.argv[1:5]
    with open(unnamed_path) as fh2:
        unnamed = set(fh2.read().split())
    with open(cum_path, newline="") as fh:
        by_name = {r["kepoi_name"]: r for r in csv.DictReader(fh) if r["koi_period"] and r["ra"]}
    ebs = _ebs(eb_path)
    total = beyond = culprit_binary = culprit_listed = 0
    with open(cls_path) as fh2:
        for line in fh2:
            if not (m := LINE.match(line)) or m[1] not in unnamed:
                continue
            total += 1
            me = by_name[m[1]]
            nb = int(m[2][4:]) if m[2].startswith("kic-") else None
            hits, same = [], []
            for eb in ebs:
                ratio = _ratio(float(me["koi_period"]), p2=float(eb["koi_period"]))
                if eb["kic"] == nb:
                    culprit_listed += 1
                    if ratio and _epoch_ok(me, b=eb):
                        same.append(eb["koi_period"].strip() + f" d {ratio}")
                elif eb["kic"] != int(me["kepid"]) and abs(float(eb["dec"]) - float(me["dec"])) <= RADIUS_ARCSEC / 3600:
                    sep = _sep(me, b=eb)
                    if 30 < sep <= RADIUS_ARCSEC and ratio and _epoch_ok(me, b=eb):
                        hits.append(f'KIC {eb["kic"]} {sep:.0f}" {ratio}')
            if hits:
                beyond += 1
                print(f'{m[1]} culprit {m[2]} at {m[3]}": parent candidate {"; ".join(hits)}')
            if same:
                culprit_binary += 1
                print(f"{m[1]} culprit {m[2]} is a catalogued binary at {'; '.join(same)}")
    print(f"unnamed neighbour KOIs {total}; with a binary parent candidate beyond 30 arcsec {beyond}")
    print(f"culprits listed in the catalogue {culprit_listed}; on the KOI's ephemeris {culprit_binary}")


if __name__ == "__main__":
    main()
