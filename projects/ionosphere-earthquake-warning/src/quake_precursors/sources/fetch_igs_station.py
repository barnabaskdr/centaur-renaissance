"""Fetch one IGS station's daily RINEX 3 observations (BKG) with CODE's final orbits and global ionosphere maps (whose
headers carry the satellite and station code biases) for a day range, skipping files already held.
Arguments: STATION_ID FIRST_DAY LAST_DAY OUT_DIR   (STATION_ID like USUD00JPN, days as YYYY-MM-DD)"""

import datetime as dt
import pathlib
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BKG = "https://igs.bkg.bund.de/root_ftp/IGS/obs/{y}/{d:03d}/{sta}_R_{y}{d:03d}0000_01D_30S_MO.crx.gz"
CODE = "https://download.aiub.unibe.ch/CODE/{y}/COD0OPSFIN_{y}{d:03d}0000_01D_{kind}.gz"
KINDS = ("05M_ORB.SP3", "01H_GIM.INX")


def _get(url: str, dest: pathlib.Path) -> str:
    if dest.exists():
        return "held"
    req = urllib.request.Request(url, headers={"User-Agent": "research-probe"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        return f"missing {e.code} {url}"
    if data[:2] != b"\x1f\x8b":  # an HTML error page served with 200
        return f"missing not-gzip {url}"
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return "ok"


def main() -> None:
    """Download every missing file, four at a time, and print what could not be had."""
    sta, out = sys.argv[1], pathlib.Path(sys.argv[4])
    d0, d1 = dt.date.fromisoformat(sys.argv[2]), dt.date.fromisoformat(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i in range((d1 - d0).days + 1):
        day = d0 + dt.timedelta(days=i)
        y, d = day.year, day.timetuple().tm_yday
        jobs.append((BKG.format(y=y, d=d, sta=sta), out / f"{day}.crx.gz"))
        jobs += [(CODE.format(y=y, d=d, kind=k), out / f"{day}.{k.split('_')[1].lower()}.gz") for k in KINDS]
    with ThreadPoolExecutor(max_workers=4) as pool:
        res = list(pool.map(lambda j: _get(*j), jobs))
    print(f"{len(jobs)} files: {res.count('ok')} fetched, {res.count('held')} held")
    for r in res:
        if r.startswith("missing"):
            print(r)


if __name__ == "__main__":
    main()
