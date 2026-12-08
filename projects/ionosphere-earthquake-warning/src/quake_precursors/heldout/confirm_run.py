"""2025-26 confirmatory rerun of the frozen R1+q (probe.md, registration 2026-12-07): `fetch` gets CODE hourly maps
2014-10-19..2026-11-30, Kp and the USGS lists into dl/confirm/; `reproduce` must give the held-out 51/108 against 0.476
before `score` runs. The frozen scripts score every M6+ event they are handed, so only 2025-26 targets' events and
their own drawn controls enter the decision. Arguments: fetch|reproduce|score|all"""

import contextlib
import csv
import datetime as dt
import ftplib
import gzip
import hashlib
import os
import random
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np

from quake_precursors.heldout.detection_bound import _upper_gap
from quake_precursors.heldout.heldout_run import (
    FROZEN_D0,
    GAP_BAR,
    P_BAR,
    PRIMARY,
    SECONDARY,
    SIDE_C,
    SIDE_N,
    _check_pins,
    _fires_consecutive,
    _gz_name,
    _holm,
    _line,
)

ROOT = Path("dl/confirm")
GIM = ROOT / "gim"
KP = ROOT / "kp.txt"
EQ_M7 = ROOT / "usgs_m7_heldout.csv"
EQ_M6 = ROOT / "usgs_m6.csv"
EMPTY = ROOT / "empty.npy"
FETCH_LOG = Path("out/confirm_fetch.tsv")
REPRO_LOG = Path("out/confirm_reproduce.log")
SCORE_LOG = Path("out/confirm_score.log")
KP_URL = "https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt"
USGS = "https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&orderby=time-asc"
M7_QUERY = "&starttime=1997-09-01&endtime=2023-02-01&minmagnitude=7&eventtype=earthquake"
M6_QUERY = "&starttime=2014-08-01&endtime=2026-11-30T23:59:59&minmagnitude=6"
GSSC = "gssc.esa.int"
AIUB = "https://download.aiub.unibe.ch/CODE"
FIRST = dt.date(2014, 10, 19)
LAST = dt.date(2026, 11, 30)
# CODE's short names end in 2022; the held-out fetch read them up to its last day, so 2014-22 is fetched as it was.
LONG_FROM = dt.date(2023, 1, 1)
HELDOUT_END = dt.date(2022, 12, 31)
TARGET_FROM = dt.date(2025, 1, 1)
HELDOUT_SEED, SEED = 19982026, 20252026
# Held-out hourly primary to reproduce: hits, events, control rate, kept control windows.
REPRO = (51, 108, 0.476, 2141)
WORKERS = 6

local = threading.local()


def _ftp() -> ftplib.FTP:
    if getattr(local, "ftp", None) is None:
        local.ftp = ftplib.FTP(GSSC, timeout=60)
        local.ftp.login("anonymous", "anonymous")
    return local.ftp


def _gssc(remote: str, *, path: Path) -> bool:
    part = path.with_suffix(".part")
    for attempt in range(4):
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
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                part.write_bytes(resp.read())
            os.replace(part, path)
            return True
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return False
            time.sleep(2 * (attempt + 1))
        except OSError:
            time.sleep(2 * (attempt + 1))
    raise OSError(f"AIUB retries exhausted for {url}")


def _fetch_day(day: dt.date) -> tuple[dt.date, str, str]:
    doy, yy = day.timetuple().tm_yday, f"{day.year % 100:02d}"
    folder = f"/gnss/products/ionex/{day.year}/{doy:03d}"
    if day < LONG_FROM:
        final, rapid = f"codg{doy:03d}0.{yy}i.Z", f"corg{doy:03d}0.{yy}i.Z"
        tries = [
            (final, lambda: _gssc(remote=f"{folder}/{final}", path=GIM / final), "gssc"),
            (final, lambda: _aiub(url=f"{AIUB}/{day.year}/CODG{doy:03d}0.{yy}I.Z", path=GIM / final), "aiub"),
            (rapid, lambda: _gssc(remote=f"{folder}/{rapid}", path=GIM / rapid), "gssc"),
        ]
    else:
        final, rapid = _gz_name(day), _gz_name(day).replace("OPSFIN", "OPSRAP")
        tries = [
            (final, lambda: _aiub(url=f"{AIUB}/{day.year}/{final}", path=GIM / final), "aiub"),
            (final, lambda: _gssc(remote=f"{folder}/{final}", path=GIM / final), "gssc"),
            (rapid, lambda: _gssc(remote=f"{folder}/{rapid}", path=GIM / rapid), "gssc"),
        ]
    for name, _get, _src in tries:
        if (GIM / name).exists():
            return day, name, "held"
    for name, get, src in tries:
        if get():
            return day, name, src
    return day, "", "missing"


def _fetch_text(url: str, *, path: Path) -> str:
    if not path.exists():
        with urllib.request.urlopen(url, timeout=180) as resp:
            path.write_bytes(resp.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return f"{path} {path.stat().st_size} bytes sha256 {digest} fetched {dt.date.today()}"


def fetch() -> None:
    """Fetch Kp, both USGS lists and every CODE day of the span, resumably."""
    GIM.mkdir(parents=True, exist_ok=True)
    for url, path in ((KP_URL, KP), (USGS + M7_QUERY, EQ_M7), (USGS + M6_QUERY, EQ_M6)):
        print(_fetch_text(url=url, path=path), flush=True)
    days = [FIRST + dt.timedelta(days=n) for n in range((LAST - FIRST).days + 1)]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        done = list(pool.map(_fetch_day, days))
    FETCH_LOG.write_text("".join(f"{day}\t{name}\t{src}\n" for day, name, src in done))
    kinds = Counter(
        ("rapid" if "corg" in name or "OPSRAP" in name else "final") if name else "missing" for _, name, _ in done
    )
    print(f"days {len(days)}: {dict(kinds)}", flush=True)


def _stage(folder: Path, *, last: dt.date) -> int:
    folder.mkdir(parents=True, exist_ok=True)
    staged = 0
    for line in FETCH_LOG.read_text().splitlines():
        day_s, name, _src = line.split("\t")
        day = dt.date.fromisoformat(day_s)
        if not name or day > last:
            continue
        target = folder / _gz_name(day)
        if not target.exists():
            if name.endswith(".Z"):
                text = subprocess.run(["gzip", "-dc", str(GIM / name)], capture_output=True, check=True).stdout
                with gzip.open(target, "wb", compresslevel=1) as out:
                    out.write(text)
            else:
                target.symlink_to((GIM / name).resolve())
        staged += 1
    return staged


def _stack(stage: Path, *, out: Path, end: dt.date) -> None:
    _check_pins()
    cmd = [sys.executable, "frozen/a_stack.py.frozen", str(stage), str(out), str(FIRST), str(end)]
    subprocess.run(cmd, check=True)


def _shift_inputs(*, eq_src: Path, end: dt.date, label: str) -> tuple[Path, Path]:
    shift = FROZEN_D0 - FIRST
    kp_path, eq_path = ROOT / f"{label}_kp.txt", ROOT / f"{label}_eq.csv"
    with kp_path.open("w") as out:
        for line in KP.read_text().splitlines():
            if line.startswith("#"):
                continue
            f = line.split()
            day = dt.date(int(f[0]), int(f[1]), int(f[2]))
            if FIRST <= day <= end:
                moved = day + shift
                out.write(" ".join([str(moved.year), str(moved.month), str(moved.day), *f[3:]]) + "\n")
    fields = ["time", "latitude", "longitude", "mag", "place"]
    with eq_src.open() as src, eq_path.open("w") as out:
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in csv.DictReader(src):
            when = dt.datetime.fromisoformat(row["time"].replace("Z", "+00:00"))
            if when.date() <= end:
                writer.writerow({**row, "time": (when + shift).isoformat()})
    return kp_path, eq_path


def _run_frozen(script: str, *, stack: Path, inputs: tuple[Path, Path], seed: int, label: str) -> tuple[dict, list]:
    kp_path, eq_path = inputs
    out_csv, log = Path(f"out/confirm_{label}.csv"), Path(f"out/confirm_{label}.log")
    drawn: list[list[int]] = []
    real_seed, real_sample = random.seed, random.sample

    def fixed_seed(_frozen: int) -> None:
        real_seed(seed)

    def recording_sample(population: list[int], k: int) -> list[int]:
        picked = real_sample(population, k)
        drawn.append(picked)
        return picked

    argv = [script, str(EMPTY), str(stack), str(kp_path), str(eq_path), str(out_csv)]
    with (
        mock.patch("numpy.load", _shared_load),
        mock.patch("numpy.concatenate", _shared_concatenate),
        mock.patch("random.seed", fixed_seed),
        mock.patch("random.sample", recording_sample),
        mock.patch("sys.argv", argv),
        log.open("w") as handle,
        contextlib.redirect_stdout(handle),
    ):
        ns = _exec_frozen(script)
    return ns, drawn


_LOADED: dict[str, np.ndarray] = {}
_REAL_LOAD, _REAL_CONCATENATE = np.load, np.concatenate


# Both frozen scripts keep a 2.2 GB stack as a global their `series` reads after exec, and two copies passed
# memguard's 4 GB kill line; one read-only array is shared instead, so a write would raise rather than leak across.
def _shared_load(file: str) -> np.ndarray:
    if file not in _LOADED:
        _LOADED[file] = _REAL_LOAD(file)
        _LOADED[file].flags.writeable = False
    return _LOADED[file]


def _shared_concatenate(arrays: list[np.ndarray]) -> np.ndarray:
    if len(arrays) == 2 and len(arrays[0]) == 0 and arrays[1].dtype == arrays[0].dtype:
        return arrays[1]
    return _REAL_CONCATENATE(arrays)


# The frozen scripts end on a diagnostic binomial print whose float comb overflows past about 1,030 events; every
# value scoring reads is set before it, so that one overflow keeps the namespace and is noted in the log.
def _exec_frozen(script: str) -> dict:
    source = Path(script).read_text()
    ns: dict = {"__name__": "__main__", "__file__": script}
    try:
        exec(compile(source, script, "exec"), ns)
    except OverflowError as err:
        frames = [f for f in traceback.extract_tb(err.__traceback__) if f.filename == script]
        if not frames or "pv = sum(comb(" not in (frames[-1].line or ""):
            raise
        print(f"diagnostic P column overflowed at line {frames[-1].lineno}; scoring does not read it")
    return ns


def reproduce() -> None:
    """Rebuild the held-out hourly stratum from the refetched maps and require its registered primary line."""
    old = dict(line.split()[::-1] for line in Path("out/gim_sha256.txt").read_text().splitlines())
    changed = 0
    for line in FETCH_LOG.read_text().splitlines():
        day_s, name, _src = line.split("\t")
        if name and dt.date.fromisoformat(day_s) <= HELDOUT_END:
            changed += old.get(f"./{name}") != hashlib.sha256((GIM / name).read_bytes()).hexdigest()
    end = HELDOUT_END + dt.timedelta(days=31)
    stage, stack = ROOT / "stage_repro", ROOT / "stack_repro.npy"
    print(f"staged {_stage(stage, last=HELDOUT_END)}; files differing from the held-out sha256 list {changed}")
    _stack(stage, out=stack, end=end)
    np.save(EMPTY, np.empty((0, 24, 71, 73), np.float32))
    inputs = _shift_inputs(eq_src=EQ_M7, end=end, label="repro")
    ns, _drawn = _run_frozen("frozen/b_rules.py.frozen", stack=stack, inputs=inputs, seed=HELDOUT_SEED, label="repro")
    ev, ct = ns["ev"][PRIMARY], ns["ct"][PRIMARY]
    got = (sum(ev), len(ev), round(float(np.mean(ct)), 3), len(ct))
    verdict = "REPRODUCED" if got == REPRO else "VOID: mismatch"
    text = f"R1+q {got[0]}/{got[1]} controls {got[2]:.3f} (n={got[3]}); registered {REPRO}\n{verdict}\n"
    REPRO_LOG.write_text(text)
    print(text, end="")


def _is_target(row: dict) -> bool:
    when = dt.datetime.fromisoformat(row["time"]) - (FROZEN_D0 - FIRST)
    return when.date() >= TARGET_FROM and not (when.year == 2025 and float(row["mag"]) >= 7)


def _target_lines(ns: dict, *, drawn: list[list[int]], keys: list[str]) -> dict[str, tuple[list[bool], list[bool]]]:
    out: dict[str, tuple[list[bool], list[bool]]] = {k: ([], []) for k in keys}
    for row, picks in zip(ns["rows"], drawn, strict=True):
        if not _is_target(row):
            continue
        when = dt.datetime.fromisoformat(row["time"])
        series = ns["series"](*next((e[1], e[2]) for e in ns["eqs"] if e[0] == when))
        for k in keys:
            out[k][0].append(bool(row[k]))
        for i in picks:
            g = ns["flags"](series, i)
            if g is not None:
                for k in keys:
                    out[k][1].append(bool(g[k][0]))
    return out


def _target_consecutive(ns: dict, *, drawn: list[list[int]]) -> tuple[list[bool], list[bool]]:
    events, controls = [], []
    for row, picks in zip(ns["rows"], drawn, strict=True):
        if not _is_target(row):
            continue
        when = dt.datetime.fromisoformat(row["time"])
        series = ns["series"](*next((e[1], e[2]) for e in ns["eqs"] if e[0] == when))
        events.append(_fires_consecutive(series, i_ref=(when.date() - FROZEN_D0).days, kp=ns["kp"]))
        controls += [_fires_consecutive(series, i_ref=i, kp=ns["kp"]) for i in picks if ns["flags"](series, i)]
    return events, controls


def _excluded(ns: dict) -> list[str]:
    scored = {row["time"] for row in ns["rows"]}
    shift = FROZEN_D0 - FIRST
    lines = []
    for when, lat, _lon, mag, place in ns["eqs"]:
        row = {"time": when.isoformat(), "mag": mag}
        if when.isoformat() in scored or not _is_target(row):
            continue
        reason = "latitude" if abs(lat) > 85 else "data gap in the 57-day lookback"
        lines.append(f"excluded {(when - shift).date()} M{mag} {place}: {reason}")
    return lines


def score() -> None:
    """Score the 2025-26 targets with the frozen primary, its side tests and the Holm list."""
    if not REPRO_LOG.exists() or "REPRODUCED" not in REPRO_LOG.read_text():
        raise SystemExit("the held-out reproduction has not passed; scoring is void")
    stage, stack = ROOT / "stage_full", ROOT / "stack_full.npy"
    print(f"staged {_stage(stage, last=LAST)}")
    _stack(stage, out=stack, end=LAST)
    np.save(EMPTY, np.empty((0, 24, 71, 73), np.float32))
    inputs = _shift_inputs(eq_src=EQ_M6, end=LAST, label="score")
    frozen, drawn = _run_frozen("frozen/b_rules.py.frozen", stack=stack, inputs=inputs, seed=SEED, label="b_rules")
    quiet, drawn_q = _run_frozen("frozen/c_quiet.py.frozen", stack=stack, inputs=inputs, seed=SEED, label="c_quiet")
    if drawn != drawn_q:
        raise SystemExit("b_rules and c_quiet drew different controls")
    with SCORE_LOG.open("w") as log, contextlib.redirect_stdout(log):
        lines = _target_lines(frozen, drawn=drawn, keys=[PRIMARY])
        side = _target_lines(quiet, drawn=drawn, keys=[SIDE_N, *SECONDARY])
        targets = [r for r in frozen["rows"] if _is_target(r)]
        print(f"targets scored {len(targets)}, M7+ {sum(float(r['mag']) >= 7 for r in targets)}")
        print("\n".join(_excluded(frozen)))
        _, ev_rate, ctrl_rate, p = _line(PRIMARY, *lines[PRIMARY])
        hits, n = sum(lines[PRIMARY][0]), len(lines[PRIMARY][0])
        gap = ev_rate - ctrl_rate
        n0 = len(lines[PRIMARY][1])
        print(f"one-sided 95% upper limit on the gap {_upper_gap(k1=hits, n1=n, p0=ctrl_rate, n0=n0):+.3f}")
        print(f"decision: P<{P_BAR} {p < P_BAR}; gap {gap:+.3f} >= {GAP_BAR} {gap >= GAP_BAR}")
        print(
            "VERDICT LINE: "
            + ("warning claim confirmed" if p < P_BAR and gap >= GAP_BAR else "held-out null confirmed")
        )
        print("side tests, outside the decision rule; the last line, 2026 M7+ alone, is exploratory:")
        _line(SIDE_N, *side[SIDE_N])
        _line(SIDE_C, *_target_consecutive(frozen, drawn=drawn))
        _holm([_line(k, *side[k]) for k in SECONDARY])
        m7 = [(r, d) for r, d in zip(frozen["rows"], drawn, strict=True) if _is_target(r) and float(r["mag"]) >= 7]
        ns7 = {"rows": [r for r, _ in m7], **{k: frozen[k] for k in ("series", "flags", "eqs")}}
        _line("R1+q M7+", *_target_lines(ns7, drawn=[d for _, d in m7], keys=[PRIMARY])[PRIMARY])
    print(SCORE_LOG.read_text(), end="")


def all_steps() -> None:
    """Fetch, reproduce, then score only if the reproduction passed."""
    fetch()
    reproduce()
    if "REPRODUCED" in REPRO_LOG.read_text():
        score()


if __name__ == "__main__":
    {"fetch": fetch, "reproduce": reproduce, "score": score, "all": all_steps}[sys.argv[1]]()
