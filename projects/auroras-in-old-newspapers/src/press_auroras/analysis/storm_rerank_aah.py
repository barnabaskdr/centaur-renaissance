"""Rerank the 278 aa* storms of 1873-1918 by the homogenised aaH of Lockwood et al. 2018 and print which cross the cuts.

Each storm keeps its NGDC aa* interval; its aaH maximum is the largest 8-point mean of 3-hourly aaH starting inside it,
labelled at its first interval as aa* onsets are, so only the index changes, not the storm boundaries.
"""

import datetime as dt
import re
from pathlib import Path

DEEP = Path("dl/data/deep")
CUTS = (10, 40)


def storms() -> list[tuple[dt.datetime, dt.datetime, int]]:
    """aastar.lst.v12 rows: onset date and hhmm, maximum, end date and hhmm, hours, aa* maximum."""
    out = []
    for line in (DEEP / "aastar.lst.v12").read_text().splitlines():
        m = re.match(
            r"(\d{4})/(\d\d)/(\d\d)\s+(\d{4})\s+\S+\s+\S+\s+(\d{4})/(\d\d)/(\d\d)\s+(\d{4})\s+\d+\s+(\d+)", line
        )
        if m and 1873 <= int(m[1]) <= 1918:
            on = dt.datetime(int(m[1]), int(m[2]), int(m[3]), int(m[4][:2]))
            end = dt.datetime(int(m[5]), int(m[6]), int(m[7]), int(m[8][:2]))
            out.append((on, end, int(m[9])))
    return out


def aah() -> dict[dt.datetime, float]:
    """aah_3h.txt rows: year, month, day, mid-interval hour (1.5 ... 22.5), year fraction, aaH, ..."""
    vals = {}
    for line in (DEEP / "aah_3h.txt").read_text().splitlines():
        f = line.split()
        if len(f) < 6 or not f[0].isdigit() or not 1872 <= int(f[0]) <= 1919:
            continue
        vals[dt.datetime(int(f[0]), int(f[1]), int(f[2]), int(float(f[3]) - 1.5))] = float(f[5])
    return vals


def main() -> None:
    """Print each aa* storm's aaH rank beside its aa* rank and which cross the cuts."""
    a, rows = aah(), storms()
    times = sorted(a)
    run = {t: sum(a[u] for u in times[i : i + 8]) / 8 for i, t in enumerate(times[:-7])}
    scored = [(on, star, max(v for t, v in run.items() if on <= t <= end)) for on, end, star in rows]
    by_star = {on: i + 1 for i, (on, _, _) in enumerate(sorted(scored, key=lambda s: -s[1]))}
    by_h = {on: i + 1 for i, (on, _, _) in enumerate(sorted(scored, key=lambda s: -s[2]))}
    print(f"{len(scored)} aa* storms 1873-1918 reranked by aaH (8-point mean starting inside each aa* interval)")
    for cut in CUTS:
        out = sorted(on for on in by_star if by_star[on] <= cut < by_h[on])
        into = sorted(on for on in by_h if by_h[on] <= cut < by_star[on])
        print(f"rank-{cut} cut: {len(out)} leave, {len(into)} enter")
        for on in out + into:
            star, h = next((s, h) for o, s, h in scored if o == on)
            print(f"  {on:%Y-%m-%d} aa* {star} rank {by_star[on]} -> aaH {h:.0f} rank {by_h[on]}")
    print("top 40 by aa*, with aaH rank:")
    for on in sorted(by_star, key=lambda on: by_star[on])[:40]:
        print(f"  {by_star[on]:2d} {on:%Y-%m-%d} aaH rank {by_h[on]}")


if __name__ == "__main__":
    main()
