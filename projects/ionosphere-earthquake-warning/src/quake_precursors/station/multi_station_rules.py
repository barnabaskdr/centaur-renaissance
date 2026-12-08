"""Both frozen station rules at one more open IGS station: Noto's PNA rule (noto_station_rule.py) on station_tec.py's
vTEC and the Kahramanmaraş DROT rule (drot_rule.py), each scored before one M7+ event and 20 random dates; call:
probe.md. The frozen modules' functions run unedited; only their station, event and code choices are passed in.
Arguments: DATA_DIR STATION LAT LON EVENT_DATE GFZ_KP_TXT DST_DIR CATALOGUE_CSV..."""

import csv
import datetime as dt
import gzip
import math
import pathlib
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import hatanaka
import numpy as np

from quake_precursors.station import station_tec as i_station_tec
from quake_precursors.station.drot_rule import DROT_BIG, DROT_MID, day_drot
from quake_precursors.station.drot_rule import WINDOW as DROT_WINDOW
from quake_precursors.station.noto_station_rule import (
    EXCLUDE_DAYS,
    EXCLUDE_KM,
    MIN_MAG,
    N_CONTROLS,
    SEED,
    _days,
    _dst,
    _km,
    _kp_f107,
    _window,
)

LEAD_DAYS = 45  # series days before the first control date, as USUD's control span began


# CODE's satellite biases with a zero station bias, for a station CODE does not list.
def _sat_only(path: pathlib.Path, station: str) -> tuple[dict[str, float], float]:
    sat = {}
    with gzip.open(path, "rt") as fh:
        for ln in fh:
            if ln[60:].startswith("PRN / BIAS / RMS") and ln[3] == "G":
                sat[ln[3:6]] = float(ln[6:16])
            elif "END OF AUX DATA" in ln:
                break
    return sat, 0.0


def _vtec(args: tuple[pathlib.Path, str, str, tuple[str, ...], bool]) -> np.ndarray:
    data, station, day, codes, zero_bias = args
    vars(i_station_tec)["CODES"] = codes
    if zero_bias:
        vars(i_station_tec)["_biases"] = _sat_only
    return i_station_tec.day_vtec((data, station, day))


def _gps_types(path: pathlib.Path) -> list[str]:
    lines = hatanaka.decompress(path.read_bytes()).decode("ascii", "replace").splitlines()
    end = next(i for i, ln in enumerate(lines) if "END OF HEADER" in ln)
    out: list[str] = []
    for i, ln in enumerate(lines[:end]):
        if ln[60:].startswith("SYS / # / OBS TYPES") and ln[0] == "G":
            n, out = int(ln[3:6]), ln[7:60].split()
            j = i
            while len(out) < n:
                j += 1
                out += lines[j][7:60].split()
    return out


def _has_bias(path: pathlib.Path, *, station: str) -> bool:
    with gzip.open(path, "rt") as fh:
        for ln in fh:
            if ln[60:].startswith("STATION / BIAS / RMS") and ln[3] == "G" and ln[6:10] == station:
                return True
            if "END OF AUX DATA" in ln:
                break
    return False


def main() -> None:
    """Print each rule's event window, its control windows and the station's day-level rates."""
    data, station = pathlib.Path(sys.argv[1]), sys.argv[2]
    here, event = (float(sys.argv[3]), float(sys.argv[4])), dt.date.fromisoformat(sys.argv[5])
    days = sorted(p.name[:10] for p in data.glob("*.crx.gz"))
    codes = ("C1W", "C2W", "L1C", "L2W")
    if "C1W" not in _gps_types(data / f"{days[len(days) // 2]}.crx.gz"):
        codes = ("C1C", "C2W", "L1C", "L2W")  # the same fallback drot_rule.py records; CODE's biases are for C1W
    zero_bias = not _has_bias(data / f"{event}.gim.inx.gz", station=station)
    print(f"{station} at {here}, event {event}: codes {codes}, station bias {'zero' if zero_bias else 'CODE'}")
    with ProcessPoolExecutor(max_workers=8) as pool:
        v = np.array(list(pool.map(_vtec, [(data, station, d, codes, zero_bias) for d in days], chunksize=4)))
        drot_vals = list(pool.map(day_drot, [(data, d) for d in days], chunksize=4))
    dates = [dt.date.fromisoformat(d) for d in days]
    quakes = set()
    for p in sys.argv[8:]:
        with open(p) as fh:
            for r in csv.DictReader(fh):
                if (
                    float(r["mag"]) >= MIN_MAG
                    and _km(here, b=(float(r["latitude"]), float(r["longitude"]))) <= EXCLUDE_KM
                ):
                    quakes.add(dt.date.fromisoformat(r["time"][:10]))
    kp, dst = _kp_f107(sys.argv[6]), _dst(sys.argv[7])
    quiet = {d: d in kp and d in dst and kp[d][0] < 5 and dst[d] > -50 and kp[d][1] < 150 for d in dates}
    print(f"{len(dates)} days held, {sum(quiet.values())} quiet; M7+ within {EXCLUDE_KM:.0f} km: "
          f"{sorted(str(q) for q in quakes if dates[0] <= q <= dates[-1])}")  # fmt: skip

    span = [dates[0] + dt.timedelta(days=LEAD_DAYS + k) for k in range((dates[-1] - dates[0]).days - LEAD_DAYS + 1)]
    pool_pna = [d for d in span if all(abs((d - q).days) > EXCLUDE_DAYS for q in quakes)]
    random.Random(SEED).shuffle(pool_pna)
    scored = _days(dates, v=v, quiet=quiet, centred=False)
    print(f"\n== Noto rule, trailing baseline: {len(scored)} scored days, {sum(s[3] for s in scored.values())} quiet")
    for col, name in ((1, "any bin"), (2, "one sustained hour")):
        got = [w for w in (_window(scored, ref=c, col=col) for c in pool_pna) if w is not None][:N_CONTROLS]
        fired = [s for s in scored.values() if s[3]]
        day_rate = sum(s[col] for s in fired) / len(fired) if fired else float("nan")
        rate = sum(got) / len(got) if got else float("nan")
        print(f"  {name}: event window fires {_window(scored, ref=event, col=col)}; controls {sum(got)} of {len(got)} "
              f"({rate:.3f}); quiet days firing {day_rate:.3f}")  # fmt: skip

    drot = {d: x for d, x in zip(dates, drot_vals, strict=True) if math.isfinite(x)}
    arr = np.array(list(drot.values()))
    print(f"\n== DROT: {len(drot)} scored days, median {np.median(arr):.1f}%, 5th-95th percentile "
          f"{np.percentile(arr, 5):.1f}-{np.percentile(arr, 95):.1f}%")  # fmt: skip
    for k in range(-5, 1):
        d = event + dt.timedelta(days=k)
        print(f"  {d} (day {k}): " + (f"{drot[d]:.1f}%" if d in drot else "unscored"))
    first, last = min(drot) + dt.timedelta(days=3), max(drot)
    pool_drot = [first + dt.timedelta(days=k) for k in range((last - first).days + 1)]
    pool_drot = [d for d in pool_drot if all(abs((d - q).days) > EXCLUDE_DAYS for q in quakes)]
    random.Random(SEED).shuffle(pool_drot)
    for line in (DROT_MID, DROT_BIG):

        def fires(ref: dt.date, line: float = line) -> bool | None:
            win = [ref - dt.timedelta(days=k) for k in DROT_WINDOW]
            return None if any(d not in drot for d in win) else any(drot[d] >= line for d in win)

        got = [w for w in map(fires, pool_drot) if w is not None][:N_CONTROLS]
        print(f"  line {line:.0f}%: event window fires {fires(event)}; controls {sum(got)} of {len(got)} "
              f"({sum(got) / len(got):.3f}); days at or over {(arr >= line).mean():.3f}")  # fmt: skip


if __name__ == "__main__":
    main()
