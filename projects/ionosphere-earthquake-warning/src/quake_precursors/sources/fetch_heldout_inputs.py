"""Fetch the 1998-2022 held-out inputs: CODE GIM daily IONEX files, GFZ Kp and the USGS M7+ list, resumably.
GIM order per day: GSSC codg, AIUB CODG, GSSC corg (rapid). Files go to data/gim_heldout/; out/gim_fetch.tsv records
the source of each day, or `missing`. An expired budget exits cleanly.
Arguments: [MINUTES]   (budget, default 25)"""

import datetime as dt
import ftplib
import hashlib
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from probe_common import containers

GSSC = "gssc.esa.int"
AIUB = "https://download.aiub.unibe.ch/CODE"
KP_URL = "https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt"
# The margins let the frozen control rule see M7+ events either side of the registered period.
USGS_URL = (
    "https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&starttime=1997-09-01&endtime=2023-02-01"
    "&minmagnitude=7&eventtype=earthquake&orderby=time-asc"
)
# Eight weeks before the first registered day: the frozen code needs a 57-day lookback.
FIRST_DAY = dt.date(1997, 11, 1)
LAST_DAY = dt.date(2022, 12, 31)
WORKERS = 4
OUT_DIR = Path("data/gim_heldout")
LOG = Path("out/gim_fetch.tsv")

local = threading.local()


def _ftp() -> ftplib.FTP:
    if getattr(local, "ftp", None) is None:
        local.ftp = ftplib.FTP(GSSC, timeout=60)
        local.ftp.login("anonymous", "anonymous")
    return local.ftp


def _gssc(remote: str, *, path: Path) -> bool:
    part = path.with_suffix(".part")
    for attempt in range(3):
        try:
            with part.open("wb") as out:
                _ftp().retrbinary(f"RETR {remote}", out.write)
            os.replace(part, path)
            return True
        except ftplib.error_perm:
            part.unlink(missing_ok=True)
            return False
        except OSError, EOFError, ftplib.error_temp, ftplib.error_reply:
            local.ftp = None
            part.unlink(missing_ok=True)
            time.sleep(2 * (attempt + 1))
    raise OSError(f"GSSC retries exhausted for {remote}")


def _aiub(url: str, *, path: Path) -> bool:
    part = path.with_suffix(".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:
            part.write_bytes(resp.read())
    except urllib.error.HTTPError as err:
        if err.code == 404:
            return False
        raise
    os.replace(part, path)
    return True


def _fetch_day(day: dt.date, *, held: frozenset[str]) -> tuple[str, str]:
    doy, yy = day.timetuple().tm_yday, f"{day.year % 100:02d}"
    final = f"codg{doy:03d}0.{yy}i.Z"
    rapid = f"corg{doy:03d}0.{yy}i.Z"
    folder = f"/gnss/products/ionex/{day.year}/{doy:03d}"
    if final in held:
        return final, "held"
    if rapid in held:
        return rapid, "held"
    if _gssc(remote=f"{folder}/{final}", path=OUT_DIR / final):
        return final, "gssc"
    if _aiub(url=f"{AIUB}/{day.year}/CODG{doy:03d}0.{yy}I.Z", path=OUT_DIR / final):
        return final, "aiub"
    if _gssc(remote=f"{folder}/{rapid}", path=OUT_DIR / rapid):
        return rapid, "gssc"
    return "", "missing"


def _fetch_text(url: str, *, path: Path) -> None:
    if not path.exists():
        with urllib.request.urlopen(url, timeout=120) as resp:
            path.write_bytes(resp.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"{path} {path.stat().st_size} bytes sha256 {digest}")


def main() -> None:
    """Fetch the held-out Kp, quake and GIM inputs within a budget in minutes."""
    budget_s = 60 * float(sys.argv[1]) if len(sys.argv) > 1 else 1500.0
    start = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _fetch_text(url=KP_URL, path=Path("data/kp_heldout.txt"))
    _fetch_text(url=USGS_URL, path=Path("data/usgs_m7_heldout.csv"))
    days = [FIRST_DAY + dt.timedelta(days=n) for n in range((LAST_DAY - FIRST_DAY).days + 1)]
    held = frozenset(containers.names(OUT_DIR))

    def task(day: dt.date) -> tuple[dt.date, str, str] | None:
        if time.monotonic() - start > budget_s:
            return None
        return (day, *_fetch_day(day, held=held))

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = list(pool.map(task, days))
    done = [r for r in results if r]
    with LOG.open("w") as log:
        for day, name, source in done:
            log.write(f"{day}\t{name}\t{source}\n")
    print(f"days {len(days)}, finished {len(done)}, missing {sum(r[2] == 'missing' for r in done)}")


if __name__ == "__main__":
    main()
