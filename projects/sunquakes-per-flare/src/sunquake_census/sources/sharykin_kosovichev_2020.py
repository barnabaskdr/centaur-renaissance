"""Sharykin & Kosovichev (2020) cycle-24 sunquake table from the arXiv 1911.04197 source, with each flare's position
from HEK's SSW Latest Events record of the same start time and GOES class (helioprojective arcsec).
Usage: sharykin_kosovichev_2020.py MS_TEX OUT_JSON"""

import json
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta

ROW = re.compile(
    r"^\s*(\d\d)\.(\d\d)\.(\d{4}) +(\d{1,2}):(\d\d)\s*&\s*([MX]\d+\.\d)\S*\s*&\s*(\d+)\s*&\s*(\d+)\s*&(.*)"
)


def rows(tex: str) -> list[dict]:
    """Table rows: start time, class, AR, disk-centre distance and the three method flags."""
    out = []
    with open(tex) as fh:
        for line in fh:
            m = ROW.match(line)
            if not m:
                continue
            d, mo, y, h, mi, cls, ar, dist, rest = m.groups()
            flags = [c.strip() for c in rest.split("&")[:3]]
            start = datetime(int(y), int(mo), int(d), int(h), int(mi))
            out.append(
                {
                    "start": start.isoformat(),
                    "goes": cls,
                    "ar": int(ar),
                    "dist": int(dist),
                    "movie": flags[0],
                    "holog": flags[1],
                    "td": flags[2],
                }
            )
    return out


def position(ev: dict) -> dict | None:
    """The SSW Latest Events flare starting within 10 min with the same class, else None."""
    t = datetime.fromisoformat(ev["start"])
    q = {
        "cosec": 2,
        "cmd": "search",
        "type": "column",
        "event_type": "fl",
        "event_starttime": (t - timedelta(minutes=10)).isoformat(),
        "event_endtime": (t + timedelta(minutes=10)).isoformat(),
        "event_coordsys": "helioprojective",
        "x1": -1200,
        "x2": 1200,
        "y1": -1200,
        "y2": 1200,
        "param0": "FRM_NAME",
        "op0": "=",
        "value0": "SSW Latest Events",
        "return": "event_starttime,event_peaktime,fl_goescls,hpc_x,hpc_y,ar_noaanum",
    }
    with urllib.request.urlopen("https://www.lmsal.com/hek/her?" + urllib.parse.urlencode(q), timeout=120) as r:
        res = json.load(r)["result"]
    hits = [r for r in res if r.get("fl_goescls") == ev["goes"]]
    if len(hits) != 1:
        return None
    h = hits[0]
    return {"hek_start": h["event_starttime"], "peak": h["event_peaktime"], "hpc": [h["hpc_x"], h["hpc_y"]]}


def main() -> None:
    """Write the table with HEK positions and print each event's distance check."""
    evs = rows(sys.argv[1])
    for ev in evs:
        ev["pos"] = position(ev)
        p = ev["pos"]
        r = round((p["hpc"][0] ** 2 + p["hpc"][1] ** 2) ** 0.5) if p else None
        print(ev["start"], ev["goes"], ev["holog"] or "-", "table", ev["dist"], "hek", r, flush=True)
        time.sleep(0.5)
    with open(sys.argv[2], "w") as fh:
        json.dump(evs, fh, indent=1)
    print(f"rows {len(evs)}; positioned {sum(e['pos'] is not None for e in evs)}")


if __name__ == "__main__":
    main()
