"""Pick geomagnetically quiet control windows matched to the eight storms that kept a new Hungarian site.

A pseudo-onset day D qualifies when 24-hour mean aa (aa* is its storm maximum) stays under the cut from D-1 to D+5, it
lies within the season margin of its storm's date a year either side, and its query range D-1 to D+14 is unread.
"""

import datetime as dt
import random
from itertools import product
from pathlib import Path

DEEP = Path("dl/data/deep")
SITE_STORMS = (
    "1882-10-01",
    "1882-11-16",
    "1892-02-12",
    "1892-08-11",
    "1898-09-08",
    "1903-10-30",
    "1905-11-14",
    "1909-09-24",
)
CUT_NT = 20.0
SEASON_DAYS = 45
PER_STORM = 3
SEED = 20261208


def _day(s: str) -> dt.date:
    return dt.date.fromisoformat(s)


def running_aa() -> dict[dt.datetime, float]:
    """aaindex_raw fixed-width rows: YYYYMMDD, eight I3 3-hourly aa, daily mean, and a closing \\x1a byte."""
    pts = []
    for line in (DEEP / "aaindex_raw").read_text().splitlines():
        if not line[:8].isdigit():
            continue
        d = dt.datetime.strptime(line[:8], "%Y%m%d")
        pts += [(d + dt.timedelta(hours=3 * i), float(line[8 + 3 * i : 11 + 3 * i])) for i in range(8)]
    return {pts[i][0]: sum(v for _, v in pts[i - 4 : i + 4]) / 8 for i in range(4, len(pts) - 4)}


def read_ranges() -> list[tuple[dt.date, dt.date]]:
    """Return the onset-1 to onset+14 query range of each of the forty storms already read."""
    onsets = {line.split("\t")[0] for line in (DEEP / "storms_top10_1873_1918.tsv").read_text().splitlines()[1:]}
    onsets |= {line.split("\t")[1] for line in (DEEP / "storms_11_40_sightings.tsv").read_text().splitlines()[1:]}
    return [(_day(o) - dt.timedelta(days=1), _day(o) + dt.timedelta(days=14)) for o in sorted(onsets)]


def main() -> None:
    """Print the picked windows as YAML rows: storm, pseudo-onset, query range, peak 24-hour mean aa."""
    aa, taken, rng = running_aa(), read_ranges(), random.Random(SEED)
    print(
        f"# {len(taken)} read ranges excluded; cut {CUT_NT} nT; +-{SEASON_DAYS} days; {PER_STORM} per storm; seed {SEED}"
    )
    for storm in SITE_STORMS:
        on, pool = _day(storm), []
        for year, k in product((-1, 0, 1), range(-SEASON_DAYS, SEASON_DAYS + 1)):
            d = on.replace(year=on.year + year) + dt.timedelta(days=k)
            span = [dt.datetime.combine(d, dt.time()) + dt.timedelta(hours=3 * i) for i in range(-8, 40)]
            peak = max(aa[t] for t in span)
            if peak < CUT_NT:
                pool.append((d, peak))
        picked = []
        for d, peak in rng.sample(pool, k=len(pool)):
            lo, hi = d - dt.timedelta(days=1), d + dt.timedelta(days=14)
            if all(hi < a or lo > b for a, b in taken):
                picked.append((d, peak))
                taken.append((lo, hi))
            if len(picked) == PER_STORM:
                break
        print(f"# {storm}: {len(pool)} quiet days in season, {len(picked)} picked")
        for d, peak in sorted(picked):
            q = f"[{d - dt.timedelta(days=1)}, {d + dt.timedelta(days=14)}]"
            print(f"- {{storm: {storm}, onset: {d}, query: {q}, peak_aa24: {peak:.1f}}}")


if __name__ == "__main__":
    main()
