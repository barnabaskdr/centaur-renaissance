"""Strong-flare held-out test, frozen in probe.md: the retuned detector, unchanged, on held-out rows at M4.7 or above.
plan writes the rows outside blind_recovery_test.py's seeded draw at that class, with nulls by its rule, which
development_rerun.py maps on h1; score applies detector_retune.py's variant at the development null maximum.
Usage: strong_flare_test.py plan EVENTS_JSON PLAN_YAML | score PLAN_YAML OUT_DIR"""

import json
import math
import random
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import yaml

from sunquake_census.heldout import blind_recovery_test as blind
from sunquake_census.heldout.detector_retune import score as variant

MIN_CLASS = (
    47.0  # M4.7 in units of C1.0: the weakest development flare the retuned detector recovered among strong ones
)
THRESHOLD = 1.92  # the highest development null under the picked variant
PASS_RECOVERY, PASS_FA, MIN_FLARES, MIN_NULLS = 0.80, 0.05, 6, 6


def _class(goes: str) -> float:
    return {"C": 1.0, "M": 10.0, "X": 100.0}[goes[0]] * float(goes[1:])


def plan(events: str, out: str) -> None:
    """List the held-out rows at or above MIN_CLASS and each one's flare-free null onsets in offset order."""
    with open(events) as fh:
        evs = json.load(fh)
    ok = [
        e
        for e in evs
        if e["holog"] == "+" and e["dist"] <= blind.MAX_DIST and e["ar"] != blind.DEV_AR and e["pos"]
        and abs(math.hypot(*e["pos"]["hpc"]) - e["dist"]) <= blind.MAX_TABLE_GAP
    ]  # fmt: skip
    spent = {e["start"] for e in random.Random(blind.SEED).sample(ok, blind.N_DRAW)}
    held = sorted(
        (e for e in ok if e["start"] not in spent and _class(e["goes"]) >= MIN_CLASS), key=lambda e: e["start"]
    )
    table = [datetime.fromisoformat(e["start"]) for e in evs]
    rows = []
    for e in held:
        t = datetime.fromisoformat(e["start"])
        nulls = []
        for h in blind.NULL_OFFSETS_H:
            n = t + timedelta(hours=h)
            lo, hi = n - timedelta(minutes=blind.BEFORE_MIN + 60), n + timedelta(minutes=125 - blind.BEFORE_MIN)
            busy = [r for r in blind._hek(lo, end=hi, frm="SWPC") if r.get("ar_noaanum") in (e["ar"], e["ar"] % 10000)]
            if not busy and not any(lo <= s <= hi for s in table):
                nulls.append(n.isoformat())
            time.sleep(0.5)
        rows.append({"id": t.strftime("%Y%m%d_%H%M"), "onset": e["start"], "goes": e["goes"], "ar": e["ar"],
                     "hpc": e["pos"]["hpc"], "nulls": nulls})  # fmt: skip
        print(rows[-1]["id"], e["goes"], e["ar"], "nulls", len(nulls), flush=True)
    Path(out).write_text(
        yaml.safe_dump({"seed": blind.SEED, "held_out_strong": len(rows), "events": rows}, sort_keys=False)
    )


def tally(plan_path: str, *, out: Path) -> None:
    """Score each mapped window with the picked variant and print recovery, false alarms and the verdict."""
    with open(plan_path) as fh:
        goes = {e["onset"].replace(":", ""): e["goes"] for e in yaml.safe_load(fh)["events"]}
    kinds = {}
    with open(out / "blind.jsonl") as fh:
        for line in fh:
            row = json.loads(line)
            for kind in ("flare", "null"):
                if row.get(kind, {}).get("status") == "scored":
                    kinds[row[kind]["onset"].replace(":", "")] = (kind, row["id"])
    fl, nu = [], []
    for p in sorted((out / "maps").glob("*.npz")):
        key = p.stem.split("_", 1)[1]
        if key not in kinds:
            continue
        d = np.load(p)
        v = variant(d["5-7"].astype(np.float32), int(d["pre"]), int(d["i_fl"]), None, (-5, 30), "top")
        kind, rid = kinds[key]
        (fl if kind == "flare" else nu).append(v)
        print(f"{kind:5s} {rid} {goes.get(key, ''):5s} {v:.2f} {'DETECTED' if v > THRESHOLD else ''}")
    rec = sum(v > THRESHOLD for v in fl) / max(len(fl), 1)
    fa = sum(v > THRESHOLD for v in nu) / max(len(nu), 1)
    print(f"scored flares {len(fl)}, nulls {len(nu)}; recovery {rec:.2f}, false alarms {fa:.2f}")
    if len(fl) < MIN_FLARES or len(nu) < MIN_NULLS:
        print("verdict: inconclusive (too few scored windows)")
    else:
        print(f"verdict: {'pass' if rec >= PASS_RECOVERY and fa < PASS_FA else 'fail'}")


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        plan(sys.argv[2], sys.argv[3])
    else:
        tally(sys.argv[2], out=Path(sys.argv[3]))
