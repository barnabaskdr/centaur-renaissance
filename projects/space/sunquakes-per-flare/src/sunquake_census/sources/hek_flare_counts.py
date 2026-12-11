"""Count GOES M/X flares per year from HEK (SWPC records), with hpc position, to size the census."""

import collections
import json
import math
import sys
import urllib.parse
import urllib.request

out = collections.Counter()
disk = collections.Counter()
rows = []
for y in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
    for half in [("01-01", "06-30"), ("07-01", "12-31")]:
        p = 1
        while True:
            q = {
                "cosec": 2,
                "cmd": "search",
                "type": "column",
                "event_type": "fl",
                "event_starttime": f"{y}-{half[0]}T00:00:00",
                "event_endtime": f"{y}-{half[1]}T23:59:59",
                "event_coordsys": "helioprojective",
                "x1": -1200,
                "x2": 1200,
                "y1": -1200,
                "y2": 1200,
                "param0": "FRM_NAME",
                "op0": "=",
                "value0": "SWPC",
                "result_limit": 500,
                "page": p,
                "return": "event_starttime,fl_goescls,hpc_x,hpc_y,ar_noaanum",
            }
            d = json.load(
                urllib.request.urlopen("https://www.lmsal.com/hek/her?" + urllib.parse.urlencode(q), timeout=120)
            )
            for r in d["result"]:
                c = (r.get("fl_goescls") or "")[:1]
                if c in "MX" and c:
                    out[(y, c)] += 1
                    x, yy = float(r.get("hpc_x") or 0), float(r.get("hpc_y") or 0)
                    if x == 0 and yy == 0:
                        disk[(y, "nopos")] += 1
                    elif math.hypot(x, yy) < 0.85 * 960:
                        disk[(y, c)] += 1
                    rows.append(r)
            if not d.get("overmax"):
                break
            p += 1
for y in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
    print(
        y,
        "M",
        out[(y, "M")],
        "X",
        out[(y, "X")],
        "within 0.85 R: M",
        disk[(y, "M")],
        "X",
        disk[(y, "X")],
        "no position",
        disk[(y, "nopos")],
    )
print("total M+X", sum(out.values()), "within 0.85R", sum(v for k, v in disk.items() if k[1] != "nopos"))
with open(sys.argv[3], "w") as fh:
    json.dump(rows, fh)
