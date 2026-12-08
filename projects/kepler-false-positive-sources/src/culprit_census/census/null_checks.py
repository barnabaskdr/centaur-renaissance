"""Two referee checks on the corrected census (erratum_recount's culprits nearest the centroid), calibrators beside:
leak bounds neighbour leakage by the 300 controls' leaked-deficit ratios; phase folds each culprit a quarter and three
quarters of a period off its KOI's epoch to catch unrelated variability.
Arguments: leak | phase | read"""

import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from culprit_census.census.all_offset_folds import _fetch, _fold
from culprit_census.census.erratum_recount import corrected

PHASE_OUT, BUDGET_S, SNR, SHIFTS = "out/phase_null.jsonl", 25 * 60, 7.0, (0.25, 0.75)


def _census() -> tuple[dict, dict, list, list]:
    srcs = {}
    with open("out/census_all.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            srcs[r["koi"]] = r
    culprit, calib = {}, []
    with open("out/census_all_xmatch.txt") as fh:
        for line in fh.read().splitlines()[1:]:
            f = [x.strip() for x in line.split("|")]
            if len(f) > 7:
                culprit[f[0]] = f[1]
                if f[7].startswith("same"):
                    calib.append(f[0])
    return srcs, culprit, corrected()[5], calib


# A source's absolute deficit is its fractional depth times its flux: leakage moves a fraction of the true source's
# deficit into a neighbour, so a culprit whose deficit exceeds the host's by more than any control's leak is not one.
def _deficit(s: dict) -> float:
    return s["depth"] * s["flux"] if s.get("depth") is not None and s.get("flux", 0) > 0 else math.nan


def leak() -> None:
    """Print the controls' leak envelope and which census culprits clear it."""
    leaks = []
    with open("out/controls300.json") as fh:
        for r in json.load(fh):
            s = [x for x in r["srcs"] if "depth" in x]
            host = next((x for x in s if x["dist"] == 0), None)
            if not host or host["snr"] < SNR or host["depth"] <= 0:
                continue
            leaks += [_deficit(x) / _deficit(host) for x in s if x["dist"] > 0 and x["snr"] >= SNR]
    leaks = [v for v in leaks if math.isfinite(v)]
    env = max(leaks)
    print(f"controls: {len(leaks)} neighbours at SNR >= {SNR} beside a host-class planet; leak ratio max {env:.3f}")
    srcs, culprit, firm, calib = _census()
    for name, kois in (("corrected census", firm), ("calibrators", calib)):
        safe, bad = 0, []
        for k in kois:
            s = [x for x in srcs[k]["srcs"] if "depth" in x]
            host = next((x for x in s if x["dist"] == 0), None)
            c = next(x for x in s if x["fname"] == culprit[k])
            ratio = _deficit(c) / _deficit(host) if host and host["depth"] > 0 else math.inf
            if ratio > env:
                safe += 1
            else:
                bad.append(f"{k}:{ratio:.2f}")
        print(f"{name}: {safe} of {len(kois)} clear the envelope; inside: {' '.join(bad)}")


def _one(k: str, *, eph: dict, culprit: dict, files: dict) -> dict:
    fn = files[culprit[k]]
    row = {"koi": k, "culprit": culprit[k]}
    if fn is None:
        return row | {"missing": True}
    p, t0, dur = eph[k]
    for sh in SHIFTS:
        try:
            m = _fold(fn, period=p, t0=t0 + sh * p, dur_h=dur)
        except (OSError, KeyError, ValueError) as err:
            m = {"err": str(err)}
        row[str(sh)] = m
    return row


def phase() -> None:
    """Fold the next culprits at the shifted epochs within the time budget, resumably."""
    _, culprit, firm, calib = _census()
    with open("data/cumulative.csv", newline="") as fh:
        eph = {r["kepoi_name"]: (float(r["koi_period"]), float(r["koi_time0bk"]), float(r["koi_duration"]))
               for r in csv.DictReader(fh) if r["kepoi_name"] in set(firm) | set(calib)}  # fmt: skip
    done = (
        {json.loads(line)["koi"] for line in Path(PHASE_OUT).read_text().splitlines()}
        if os.path.exists(PHASE_OUT)
        else set()
    )
    todo = [k for k in firm + calib if k not in done]
    start = time.monotonic()
    with open(PHASE_OUT, "a") as fh, ThreadPoolExecutor(8) as ex:
        for i in range(0, len(todo), 16):
            if time.monotonic() - start > BUDGET_S:
                break
            batch = todo[i : i + 16]
            names = sorted({culprit[k] for k in batch})
            fetched = dict(zip(names, ex.map(_fetch, names), strict=True))
            files = {n: fn for n, (fn, _) in fetched.items()}
            for row in ex.map(
                lambda k: _one(k, eph=eph, culprit=culprit, files=files),  # noqa: B023 runs pre-rebind
                batch,
            ):
                fh.write(json.dumps(row) + "\n")
                fh.flush()
            for fn, new in fetched.values():
                if new and fn:
                    os.remove(fn)
    with open(PHASE_OUT) as fh2:
        left = len(todo) - sum(1 for _ in fh2) + len(done)
    print(f"{left} culprits left")


def read() -> None:
    """Print the phase-null flags, then the firm count once both checks are read."""
    srcs, _, firm, calib = _census()
    with open(PHASE_OUT) as fh:
        rows = {r["koi"]: r for r in map(json.loads, fh)}
    for name, kois in (("corrected census", firm), ("calibrators", calib)):
        flagged, unmeasured = [], 0
        for k in kois:
            r = rows.get(k, {})
            on = next(x for x in srcs[k]["srcs"] if x["fname"] == r.get("culprit"))
            folds = [r.get(str(sh)) or {} for sh in SHIFTS]
            if not all("snr" in f for f in folds):
                unmeasured += 1
            if any(f.get("snr", 0) >= SNR and f["depth"] >= 0.5 * on["depth"] for f in folds):
                flagged.append(k)
        print(f"{name}: {len(kois)}; unmeasured {unmeasured}; flagged {len(flagged)}: {' '.join(flagged)}")


if __name__ == "__main__":
    {"leak": leak, "phase": phase, "read": read}[sys.argv[1]]()
