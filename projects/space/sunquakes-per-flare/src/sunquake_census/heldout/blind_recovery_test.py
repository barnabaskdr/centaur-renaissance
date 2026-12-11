"""Blind recovery test, frozen in probe.md: time_distance_egression.py's score, unchanged, at 2.0 times baseline on a
seeded draw of Sharykin & Kosovichev's cycle-24 sunquakes, each with a flare-free same-region window as its null, both
localised at the largest 45 s Doppler jump near the reference position after (fake) onset. Usage: blind_recovery_test.py
plan EVENTS_JSON PLAN_YAML | run PLAN_YAML TAUS_YAML OUT_DIR SCRATCH | score PLAN_YAML OUT_DIR"""

import json
import math
import random
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import yaml
from astropy.io import fits

from sunquake_census.method.time_distance_egression import bandpass, patch, score

N_DRAW, SEED, MAX_TABLE_GAP, MAX_DIST = 30, 20261111, 150.0, 800.0  # events; arcsec, SSW vs table and disk distance
DEV_AR = 12673  # the region the detector was developed on
NULL_OFFSETS_H = (-24, 24, -48, 48, -12, 12, -36, 36, -72, 72)  # first flare-free, on-disk one is used
BEFORE_MIN, SPAN = 55, "2h"  # window from 55 min before onset; 160 frames
MIN_FRAMES, AFTER_FRAMES, LOC_ARCSEC, THRESHOLD = 155, 30, 120.0, 2.0
PASS_RECOVERY, PASS_FA, MIN_USABLE = 0.80, 0.05, 25
KEYS = "T_REC,QUALITY,CRPIX1,CRPIX2,CDELT1,CROTA2,CRLT_OBS,CRLN_OBS,RSUN_OBS"


def _tai(t: datetime) -> datetime:
    leap = [(datetime(2012, 7, 1), 34), (datetime(2015, 7, 1), 35), (datetime(2017, 1, 1), 36)]
    return t + timedelta(seconds=next((s for d, s in leap if t < d), 37))


def _hek(start: datetime, *, end: datetime, frm: str) -> list[dict]:
    q = {
        "cosec": 2, "cmd": "search", "type": "column", "event_type": "fl",
        "event_starttime": start.isoformat(), "event_endtime": end.isoformat(),
        "event_coordsys": "helioprojective", "x1": -1200, "x2": 1200, "y1": -1200, "y2": 1200,
        "param0": "FRM_NAME", "op0": "=", "value0": frm,
        "return": "event_starttime,event_endtime,fl_goescls,ar_noaanum",
    }  # fmt: skip
    with urllib.request.urlopen("https://www.lmsal.com/hek/her?" + urllib.parse.urlencode(q), timeout=120) as r:
        return json.load(r)["result"]


def plan(events: str, out: str) -> None:
    """Draw the seeded sample and list each event's flare-free null onsets in offset order."""
    with open(events) as fh:
        evs = json.load(fh)
    ok = [
        e
        for e in evs
        if e["holog"] == "+" and e["dist"] <= MAX_DIST and e["ar"] != DEV_AR and e["pos"]
        and abs(math.hypot(*e["pos"]["hpc"]) - e["dist"]) <= MAX_TABLE_GAP
    ]  # fmt: skip
    draw = sorted(random.Random(SEED).sample(ok, N_DRAW), key=lambda e: e["start"])
    table = [datetime.fromisoformat(e["start"]) for e in evs]
    rows = []
    for e in draw:
        t = datetime.fromisoformat(e["start"])
        nulls = []
        for h in NULL_OFFSETS_H:
            n = t + timedelta(hours=h)
            lo, hi = n - timedelta(minutes=BEFORE_MIN + 60), n + timedelta(minutes=125 - BEFORE_MIN)
            busy = [r for r in _hek(lo, end=hi, frm="SWPC") if r.get("ar_noaanum") in (e["ar"], e["ar"] % 10000)]
            if not busy and not any(lo <= s <= hi for s in table):
                nulls.append(n.isoformat())
            time.sleep(0.5)
        rows.append({"id": t.strftime("%Y%m%d_%H%M"), "onset": e["start"], "goes": e["goes"], "ar": e["ar"],
                     "hpc": e["pos"]["hpc"], "nulls": nulls})  # fmt: skip
        print(rows[-1]["id"], e["goes"], e["ar"], "nulls", len(nulls), flush=True)
    Path(out).write_text(yaml.safe_dump({"seed": SEED, "eligible": len(ok), "events": rows}, sort_keys=False))


def _info(t0: datetime, *, span: str) -> tuple[list[dict], list[str]]:
    ds = f"hmi.V_45s[{t0:%Y.%m.%d_%H:%M:%S}_TAI/{span}]"
    q = urllib.parse.urlencode({"ds": ds, "op": "rs_list", "key": KEYS, "seg": "Dopplergram"})
    with urllib.request.urlopen(f"http://jsoc.stanford.edu/cgi-bin/ajax/jsoc_info?{q}", timeout=300) as r:
        d = json.load(r)
    cols = {k["name"]: k["values"] for k in d["keywords"]}
    recs = [{n: cols[n][i] for n in cols} for i in range(len(cols["T_REC"]))]
    return recs, d["segments"][0]["values"]


def _to_hg(x: float, y: float, k: dict) -> tuple[float, float]:
    r, b0 = float(k["RSUN_OBS"]), math.radians(float(k["CRLT_OBS"]))
    xn, yn = x / r, y / r
    zn = math.sqrt(max(0.0, 1 - xn * xn - yn * yn))
    lat = math.asin(yn * math.cos(b0) + zn * math.sin(b0))
    return math.degrees(math.atan2(xn, zn * math.cos(b0) - yn * math.sin(b0))), math.degrees(lat)


def _to_hpc(lon_w: float, lat: float, k: dict) -> tuple[float, float]:
    r, b0, lam, phi = float(k["RSUN_OBS"]), math.radians(float(k["CRLT_OBS"])), math.radians(lon_w), math.radians(lat)
    return r * math.cos(phi) * math.sin(lam), r * (
        math.sin(phi) * math.cos(b0) - math.cos(phi) * math.cos(lam) * math.sin(b0)
    )


def _fetch(paths: list[str], *, names: list[Path]) -> None:
    jobs = "".join(
        f"{n}\nhttps://jsoc1.stanford.edu{p}\n" for p, n in zip(paths, names, strict=False) if not n.exists()
    )
    fetch_one = 'curl -sf -m 300 -o "$0.part" "$1" && mv "$0.part" "$0"'
    subprocess.run(["xargs", "-P", "8", "-n", "2", "sh", "-c", fetch_one],
                   input=jobs, text=True, check=False)  # fmt: skip


def _localise(files: list[Path], recs: list[dict], i0: int, ref: tuple[float, float]) -> tuple[float, float, float]:
    k = recs[i0]
    cd, half = float(k["CDELT1"]), int(LOC_ARCSEC / float(k["CDELT1"]))
    cx, cy = round(float(k["CRPIX1"]) - 1 - ref[0] / cd), round(float(k["CRPIX2"]) - 1 - ref[1] / cd)
    yy, xx = np.indices((2 * half + 1, 2 * half + 1)) - half
    disk = np.hypot(yy, xx) <= half
    best, prev = (-1.0, 0, 0), None
    for f in files[i0 - 1 : i0 + AFTER_FRAMES]:
        with fits.open(f) as h:
            box = np.nan_to_num(h[1].data[cy - half : cy + half + 1, cx - half : cx + half + 1].astype(np.float64))
        if prev is not None:
            d = np.where(disk, np.abs(box - prev), 0.0)
            j = np.unravel_index(np.argmax(d), d.shape)
            best = max(best, (float(d[j]), int(j[0]), int(j[1])))
        prev = box
    py, px = cy - half + best[1], cx - half + best[2]
    return (float(k["CRPIX1"]) - 1 - px) * cd, (float(k["CRPIX2"]) - 1 - py) * cd, best[0]


def window(onset: datetime, ref_carr: tuple[float, float], taus: list[int], scratch: Path) -> dict:
    """Fetch, localise and score one window, or say why it is unusable; frames are deleted afterwards."""
    recs, paths = _info(_tai(onset) - timedelta(minutes=BEFORE_MIN), span=SPAN)
    good = [i for i, k in enumerate(recs) if int(k["QUALITY"], 16) == 0 and paths[i].endswith(".fits")]
    t_on = _tai(onset).strftime("%Y.%m.%d_%H:%M:%S_TAI")
    i0 = next(i for i, k in enumerate(recs) if k["T_REC"] >= t_on)
    k0 = recs[i0]
    if "MISSING" in (k0["CRLN_OBS"], k0["CRLT_OBS"], k0["RSUN_OBS"]):
        return {"onset": onset.isoformat(), "frames": len(good), "status": "no-keys"}
    lon_w, lat = ref_carr[0] - float(k0["CRLN_OBS"]), ref_carr[1]
    ref = _to_hpc(lon_w, lat, k0)
    row = {"onset": onset.isoformat(), "frames": len(good), "ref_hpc": [round(v, 1) for v in ref]}
    if math.hypot(*ref) > MAX_DIST or abs(lon_w) > 85:
        return row | {"status": "off-disk"}
    scratch.mkdir(parents=True, exist_ok=True)
    names = [scratch / f"dop_{recs[i]['T_REC'][:10].replace('.', '')}_{recs[i]['T_REC'][11:19].replace(':', '')}.fits"
             for i in range(len(recs))]  # fmt: skip
    _fetch([paths[i] for i in good], names=[names[i] for i in good])
    have = [i for i in good if names[i].exists()]
    row["frames"] = len(have)
    if len(have) < MIN_FRAMES or (i0 - 1) not in have or any(i not in have for i in range(i0, i0 + AFTER_FRAMES)):
        shutil.rmtree(scratch)
        return row | {"status": "gaps"}
    sx, sy, jump = _localise(names, recs, i0, ref)
    site_w, site_lat = _to_hg(sx, sy, k0)
    keys = {recs[i]["T_REC"]: {n: float(recs[i][n]) for n in KEYS.split(",")[2:]} for i in have}
    first = recs[have[0]]
    raw, _ = patch(
        [str(names[i]) for i in have],
        keys=keys,
        lon_w=site_w + float(k0["CRLN_OBS"]) - float(first["CRLN_OBS"]),
        lat=site_lat,
    )
    cube = np.empty((len(recs), *raw.shape[1:]), np.float32)
    for a in range(raw.shape[1]):  # linear fill of missing slots along time, row by row to bound memory
        cube[:, a] = np.array([np.interp(np.arange(len(recs)), have, raw[:, a, b]) for b in range(raw.shape[2])]).T
    cube = cube[have[0] : have[-1] + 1]
    ratio = score(bandpass(cube), taus, i0 - have[0])[0]
    shutil.rmtree(scratch)
    return row | {"status": "scored", "site_hpc": [round(sx, 1), round(sy, 1)], "jump_ms": round(jump), "ratio": ratio}


def run(plan_path: str, taus_path: str, out: Path, scratch: Path) -> None:
    """Score every event and its first usable null, appending rows to OUT_DIR/blind.jsonl; resumes by id."""
    with open(plan_path) as fh, open(taus_path) as fh2:
        p, taus = yaml.safe_load(fh), yaml.safe_load(fh2)
    log = out / "blind.jsonl"
    done = {r["id"] for r in map(json.loads, log.read_text().splitlines())} if log.exists() else set()
    for e in p["events"]:
        if e["id"] in done:
            continue
        t = datetime.fromisoformat(e["onset"])
        k = _info(_tai(t), span="45s")[0][0]
        if k["CRLN_OBS"] == "MISSING":
            with open(log, "a") as f:
                f.write(json.dumps({"id": e["id"], "flare": {"onset": e["onset"], "status": "no-keys"}}) + "\n")
            continue
        carr = _to_hg(*e["hpc"], k)
        carr = (carr[0] + float(k["CRLN_OBS"]), carr[1])
        rows = {"flare": window(t, carr, taus, scratch / e["id"])}
        for n in e["nulls"]:
            rows["null"] = window(datetime.fromisoformat(n), carr, taus, scratch / f"{e['id']}_null")
            if rows["null"]["status"] == "scored":
                break
        with open(log, "a") as f:
            f.write(json.dumps({"id": e["id"], **rows}) + "\n")
        print(e["id"], {k: (v["status"], round(v.get("ratio", 0), 2)) for k, v in rows.items()}, flush=True)


def tally(plan_path: str, *, out: Path) -> None:
    """Print recovery, false-alarm rate and the frozen verdict."""
    with open(out / "blind.jsonl") as fh:
        rows = [json.loads(x) for x in fh]
    with open(plan_path) as fh:
        if len(rows) != len(yaml.safe_load(fh)["events"]):
            raise SystemExit("run incomplete")
    for side in ("flare", "null"):
        s = [r[side]["ratio"] for r in rows if r.get(side, {}).get("status") == "scored"]
        hit = sum(v >= THRESHOLD for v in s)
        print(f"{side}: scored {len(s)}/{len(rows)}; at or above {THRESHOLD}x {hit} ({hit / max(len(s), 1):.2f}); "
              f"ratios {' '.join(f'{v:.2f}' for v in sorted(s))}")  # fmt: skip
    fl = [r["flare"]["ratio"] for r in rows if r["flare"]["status"] == "scored"]
    nu = [r["null"]["ratio"] for r in rows if r.get("null", {}).get("status") == "scored"]
    if min(len(fl), len(nu)) < MIN_USABLE:
        print(f"inconclusive: fewer than {MIN_USABLE} usable windows on a side")
        return
    rec, fa = np.mean(np.array(fl) >= THRESHOLD), np.mean(np.array(nu) >= THRESHOLD)
    print(f"recovery {rec:.2f} (needs >= {PASS_RECOVERY}); false alarms {fa:.3f} (needs < {PASS_FA})")
    print(f"second kill criterion passes: {rec >= PASS_RECOVERY and fa < PASS_FA}")


def main() -> None:
    """Dispatch the stage."""
    stage, a = sys.argv[1], sys.argv[2:]
    if stage == "plan":
        plan(a[0], a[1])
    elif stage == "run":
        run(a[0], a[1], Path(a[2]), Path(a[3]))
    else:
        tally(a[0], out=Path(a[1]))


if __name__ == "__main__":
    main()
