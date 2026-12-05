"""Second hourly product for the frozen held-out test: UPC's UQRG 15-minute maps, sampled on the hour, extend the
hourly stratum back before CODE's hourly maps begin (2014-10-19) and replicate it after. stack_gim_maps.py and
published_rules.py run unchanged through heldout_run.py's frozen harness; strata rules: probe.md, addendum 2026-11-19.
Arguments: fetch [MINUTES]|fill|stage|stack|score|agree"""

import csv
import datetime as dt
import ftplib
import gzip
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from probe_common import containers

from quake_precursors.heldout.heldout_run import (
    BLOCK,
    EPOCH,
    PRIMARY,
    Stratum,
    _check_pins,
    _gz_name,
    _score_stratum,
)

GSSC = "gssc.esa.int"
FIRST_DAY = dt.date(2006, 7, 1)
CODE_HOURLY = dt.date(2014, 10, 19)
LAST_DAY = dt.date(2022, 12, 31)
RAW = Path("data/uqrg")
LOG = Path("out/l_uqrg_fetch.tsv")
FILL = Path("out/l_uqrg_fill.tsv")
UPC = "https://chapman.upc.es/tomion/rapid/{y}/{doy:03d}_{ymd}.15min/{name}"
CODE_CSV = Path("out/e_hourly_b_rules.csv")
local = threading.local()


def _ftp() -> ftplib.FTP:
    if getattr(local, "ftp", None) is None:
        local.ftp = ftplib.FTP(GSSC, timeout=60)
        local.ftp.login("anonymous", "anonymous")
    return local.ftp


def _fetch_day(day: dt.date, *, held: frozenset[str]) -> str:
    doy = day.timetuple().tm_yday
    name = f"uqrg{doy:03d}0.{day.year % 100:02d}i.Z"
    if name in held:
        return name
    part = RAW / f"{name}.part"
    for attempt in range(3):
        try:
            with part.open("wb") as out:
                _ftp().retrbinary(f"RETR /gnss/products/ionex/{day.year}/{doy:03d}/{name}", out.write)
            os.replace(part, RAW / name)
            return name
        except ftplib.error_perm:
            part.unlink(missing_ok=True)
            return ""
        except OSError, EOFError, ftplib.error_temp, ftplib.error_reply:
            local.ftp = None
            part.unlink(missing_ok=True)
            time.sleep(2 * (attempt + 1))
    raise OSError(f"GSSC retries exhausted for {name}")


def fetch() -> None:
    """Fetch every UQRG day not yet held, within a budget in minutes, then log the days and pack the store."""
    budget_s = 60 * float(sys.argv[2])
    start = time.monotonic()
    RAW.mkdir(parents=True, exist_ok=True)
    held = frozenset(containers.names(RAW))
    days = [FIRST_DAY + dt.timedelta(days=n) for n in range((LAST_DAY - FIRST_DAY).days + 1)]

    def task(day: dt.date) -> tuple[dt.date, str] | None:
        return None if time.monotonic() - start > budget_s else (day, _fetch_day(day=day, held=held))

    with ThreadPoolExecutor(max_workers=4) as pool:
        done = [r for r in pool.map(task, days) if r]
    complete = len(done) == len(days)
    if complete:
        LOG.write_text("".join(f"{day}\t{name}\n" for day, name in done))
    containers.pack(RAW)
    print(f"days {len(days)}, finished {len(done)}, missing {sum(not n for _, n in done)}, complete {complete}")


def _fill_day(day: dt.date, *, client: httpx.Client) -> str:
    doy = day.timetuple().tm_yday
    name = f"uqrg{doy:03d}0.{day.year % 100:02d}i.Z"
    r = client.get(UPC.format(y=day.year, doy=doy, ymd=day.strftime("%y%m%d"), name=name))
    if r.status_code == 404:
        return ""
    r.raise_for_status()
    (RAW / name).write_bytes(r.content)
    return name


def fill() -> None:
    """Fetch the days GSSC lacks from UPC's own archive, then log them and pack the store."""
    missing = [dt.date.fromisoformat(d) for d, n in (x.split("\t") for x in LOG.read_text().splitlines()) if not n]
    with httpx.Client(timeout=120, follow_redirects=True) as client, ThreadPoolExecutor(max_workers=4) as pool:
        got = list(pool.map(lambda day: (day, _fill_day(day=day, client=client)), missing))
    FILL.write_text("".join(f"{day}\t{name}\n" for day, name in got))
    containers.pack(RAW)
    print(f"missing {len(missing)}, filled {sum(bool(n) for _, n in got)}")


def _stage_day(row: tuple[dt.date, str], *, store: containers.Store) -> tuple[dt.date, int]:
    day, name = row
    text = subprocess.run(["gzip", "-dc"], input=store.read(name), capture_output=True, check=True).stdout
    body = text.decode("latin1").split("START OF RMS MAP")[0]
    blocks = BLOCK.findall(body)
    hourly = {}
    for block in blocks:
        year, month, date, hour, minute = map(int, EPOCH.findall(block)[0].split()[:5])
        # UQRG labels the closing map 24:00, which datetime refuses
        when = dt.datetime(year, month, date) + dt.timedelta(hours=hour, minutes=minute)
        if when.date() == day and when.minute == 0:
            hourly[when.hour] = block
    if len(hourly) == 24:
        folder = Path(f"data/stage_uqrg_{'new' if day < CODE_HOURLY else 'rep'}")
        with gzip.open(folder / _gz_name(day), "wt", compresslevel=1, encoding="latin1") as out:
            out.write(body[: body.index(blocks[0])] + "".join(hourly[h] for h in range(24)))
    return day, len(hourly)


def stage() -> None:
    """Keep the 24 on-the-hour maps of each fetched day, split at CODE's first hourly day."""
    lines = LOG.read_text().splitlines() + (FILL.read_text().splitlines() if FILL.exists() else [])
    rows = [(dt.date.fromisoformat(d), n) for d, n in (line.split("\t") for line in lines) if n]
    for side in ("new", "rep"):
        Path(f"data/stage_uqrg_{side}").mkdir(exist_ok=True)
    with containers.Store(RAW) as store, ThreadPoolExecutor(max_workers=6) as pool:
        out = list(pool.map(lambda row: _stage_day(row=row, store=store), rows))
    full = [d for d, n in out if n == 24]
    print(f"fetched {len(rows)}, with 24 hourly maps {len(full)}, first {min(full)}, last {max(full)}")


def _strata() -> list[Stratum]:
    first = min(dt.date.fromisoformat(n.split("_")[1][:4] + "-01-01") + dt.timedelta(int(n.split("_")[1][4:7]) - 1)
                for n in os.listdir("data/stage_uqrg_new"))  # fmt: skip
    return [
        Stratum(name="uqrg_new", first=first, last_map=CODE_HOURLY - dt.timedelta(days=1)),
        Stratum(name="uqrg_rep", first=CODE_HOURLY, last_map=LAST_DAY),
    ]


def stack() -> None:
    """Call the pinned stack_gim_maps.py bytes over each stratum."""
    _check_pins()
    for s in _strata():
        cmd = [sys.executable, "frozen/a_stack.py.frozen", str(s.stage), str(s.stack), str(s.first), str(s.end)]
        subprocess.run(cmd, check=True)


def _flags(path: Path) -> dict[str, int]:
    # both hourly strata start on CODE_HOURLY, so their shifted event times match
    with path.open() as f:
        return {row["time"][:16]: int(row[PRIMARY]) for row in csv.DictReader(f)}


def score() -> None:
    """Score both strata under the frozen harness."""
    _check_pins()
    for s in _strata():
        _score_stratum(s=s)


def agree() -> None:
    """Compare CODE's and UQRG's primary flags on shared events, apart from score, where b_rules' CSV is unflushed."""
    code, uqrg = _flags(CODE_CSV), _flags(Path("out/e_uqrg_rep_b_rules.csv"))
    both = sorted(set(code) & set(uqrg))
    same = sum(code[t] == uqrg[t] for t in both)
    print(f"R1+q on the same events, CODE vs UQRG: {len(both)} shared, agree {same}, "
          f"CODE fires {sum(code[t] for t in both)}, UQRG fires {sum(uqrg[t] for t in both)}")  # fmt: skip


if __name__ == "__main__":
    {"fetch": fetch, "fill": fill, "stage": stage, "stack": stack, "score": score, "agree": agree}[sys.argv[1]]()
