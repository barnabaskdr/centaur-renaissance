"""Held-out 1998-2022 run of the frozen audit: `stage` sorts IONEX days by cadence, `stack` calls stack_gim_maps.py,
`score` runs published_rules.py and c_quiet.py unchanged over each stratum and applies the registered decision rule.
The frozen scripts pin D0 and the seed: dates shift into D0's frame in their inputs and back in the outputs, and
random.seed is patched at call time; strata rules: probe.md, addendum 2026-11-06. Arguments: stage|stack|power|score"""

import contextlib
import csv
import datetime as dt
import gzip
import hashlib
import random
import re
import runpy
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import comb
from pathlib import Path
from unittest import mock

import numpy as np
from probe_common import containers

SEED = 19982026
# The frozen scripts' bytes, run unchanged; the suffix keeps lint and type checks off them.
PINS = {
    "frozen/a_stack.py.frozen": "6f7fa5916c4c5a011f2e3c80df583513eb418759a9dd13eb83bbb63e0e500328",
    "frozen/b_rules.py.frozen": "28c2b24a61c9d76e76ebd2d5b3dbd95eb5fd741fe81261ca7ed8d82eba508f92",
    "frozen/c_quiet.py.frozen": "b310bb25c8ddbfe919c823ec015c281ce1db3b9ae9d40784c51d762624dc15e2",
}
FROZEN_D0 = dt.date(2022, 10, 17)
LOOKBACK = 57
REGISTERED_START = dt.date(1998, 1, 1)
REGISTERED_END = dt.date(2022, 12, 31)
# A margin past the last map keeps later M7+ events in the frozen control rule's near list.
MARGIN = 31
PRIMARY = "R1+q"
SIDE_N = "R1+qN"
SIDE_C = "R1c+q"
NOTO = "N4+qN"
RULES = ("R2", "R3", "R4", "R5", "S2", "S3", "S4", "S5")
SECONDARY = ("R1", *RULES, *(f"{r}+q" for r in RULES), NOTO)
P_BAR, GAP_BAR, HOLM_BAR = 0.01, 0.10, 0.05
DISCOVERY_CONTROL_RATE = 0.479

GIM = Path("data/gim_heldout")
FETCH_LOG = Path("out/gim_fetch.tsv")
CADENCE_LOG = Path("out/e_cadence.tsv")
KP = Path("data/kp_heldout.txt")
EQ = Path("data/usgs_m7_heldout.csv")
EMPTY = Path("data/e_empty.npy")
BLOCK = re.compile(r"^ *\d+ +START OF TEC MAP *\n(?s:.*?)^ *\d+ +END OF TEC MAP *\n", re.M)
EPOCH = re.compile(r"^(.{60})EPOCH OF CURRENT MAP *$", re.M)


@dataclass(frozen=True, slots=True)
class Stratum:
    name: str
    first: dt.date
    last_map: dt.date

    @property
    def stage(self) -> Path:
        """Return the folder of staged daily maps."""
        return Path(f"data/stage_{self.name}")

    @property
    def stack(self) -> Path:
        """Return the stacked-map array path."""
        return Path(f"data/stack_{self.name}.npy")

    @property
    def end(self) -> dt.date:
        """Return the last day read, with the margin after the last map."""
        return self.last_map + dt.timedelta(days=MARGIN)


def _gz_name(day: dt.date) -> str:
    return f"COD0OPSFIN_{day.year}{day.timetuple().tm_yday:03d}0000_01D_01H_GIM.INX.gz"


def _epoch_line(when: dt.datetime) -> str:
    stamp = "".join(f"{v:6d}" for v in (when.year, when.month, when.day, when.hour, 0, 0))
    return f"{stamp:<60}EPOCH OF CURRENT MAP\n"


def _stage_day(row: tuple[dt.date, str], *, store: containers.Store) -> tuple[dt.date, str, str]:
    day, name = row
    data = store.read(name)
    text = subprocess.run(["gzip", "-dc"], input=data, capture_output=True, check=True).stdout.decode("latin1")
    body = text.split("START OF RMS MAP")[0]
    blocks = BLOCK.findall(body)
    on_day: dict[int, str] = {}
    for block in blocks:
        year, month, date, hour, minute = map(int, EPOCH.findall(block)[0].split()[:5])
        when = dt.datetime(year, month, date, hour, minute)
        if when.date() == day and when.minute == 0:
            on_day[when.hour] = block
    if len(on_day) == 24:
        with gzip.open(Path("data/stage_hourly") / _gz_name(day), "wt", compresslevel=1, encoding="latin1") as out:
            out.write(text)
        return day, name, "hourly"
    if len({h // 2 for h in on_day}) == 12 and len(on_day) == 12:
        # A 2-hourly map fills both hours of its bin, so six hours means three maps; no value is invented.
        header = body[: body.index(blocks[0])]
        with gzip.open(Path("data/stage_held") / _gz_name(day), "wt", compresslevel=1, encoding="latin1") as out:
            out.write(header)
            for hour, block in sorted(on_day.items()):
                for filled in (hour // 2 * 2, hour // 2 * 2 + 1):
                    when = dt.datetime(day.year, day.month, day.day, filled)
                    out.write(EPOCH.sub(lambda _: _epoch_line(when).rstrip("\n"), block))  # noqa: B023 - used in-loop
        return day, name, "2-hourly"
    return day, name, f"other-{len(on_day)}"


def stage() -> None:
    """Sort every fetched day by cadence and write stack_gim_maps.py's file names."""
    rows = []
    for line in FETCH_LOG.read_text().splitlines():
        day, name, _source = line.split("\t")
        if name:
            rows.append((dt.date.fromisoformat(day), name))
    Path("data/stage_hourly").mkdir(exist_ok=True)
    Path("data/stage_held").mkdir(exist_ok=True)
    with containers.Store(GIM) as store, ThreadPoolExecutor(max_workers=6) as pool:
        out = sorted(pool.map(lambda row: _stage_day(row, store=store), rows))
    CADENCE_LOG.write_text("".join(f"{day}\t{name}\t{cad}\n" for day, name, cad in out))
    print(Counter((day.year, cad) for day, _, cad in out))
    print("first hourly", min(day for day, _, cad in out if cad == "hourly"))
    print("last 2-hourly", max(day for day, _, cad in out if cad == "2-hourly"))


def _strata() -> list[Stratum]:
    days = [line.split("\t") for line in CADENCE_LOG.read_text().splitlines()]
    hourly = min(dt.date.fromisoformat(d) for d, _, cad in days if cad == "hourly")
    held_first = min(dt.date.fromisoformat(d) for d, _, cad in days if cad == "2-hourly")
    return [
        Stratum(name="hourly", first=hourly, last_map=REGISTERED_END),
        Stratum(name="held", first=held_first, last_map=hourly - dt.timedelta(days=1)),
    ]


def stack() -> None:
    """Call the pinned stack_gim_maps.py bytes over each stratum; days past the last map stay NaN."""
    _check_pins()
    for s in _strata():
        cmd = [sys.executable, "frozen/a_stack.py.frozen", str(s.stage), str(s.stack), str(s.first), str(s.end)]
        subprocess.run(cmd, check=True)


def _check_pins() -> None:
    for path, want in PINS.items():
        got = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"{path} is {got}, pinned {want}")


def _shift_inputs(s: Stratum, *, shift: dt.timedelta) -> tuple[Path, Path]:
    kp_path, eq_path = Path(f"data/e_{s.name}_kp.txt"), Path(f"data/e_{s.name}_eq.csv")
    with kp_path.open("w") as out:
        for line in KP.read_text().splitlines():
            if line.startswith("#"):
                continue
            f = line.split()
            day = dt.date(int(f[0]), int(f[1]), int(f[2]))
            if s.first <= day <= s.end:
                moved = day + shift
                out.write(" ".join([str(moved.year), str(moved.month), str(moved.day), *f[3:]]) + "\n")
    with EQ.open() as src, eq_path.open("w") as out:
        writer = csv.DictWriter(
            out, fieldnames=["time", "latitude", "longitude", "mag", "place"], extrasaction="ignore"
        )
        writer.writeheader()
        for row in csv.DictReader(src):
            when = dt.datetime.fromisoformat(row["time"].replace("Z", "+00:00"))
            if when.date() <= s.end:
                writer.writerow({**row, "time": (when + shift).isoformat()})
    return kp_path, eq_path


def _run_frozen(script: str, *, s: Stratum, inputs: tuple[Path, Path], label: str) -> tuple[dict, list[list[int]]]:
    kp_path, eq_path = inputs
    out_csv, log = Path(f"out/e_{s.name}_{label}.csv"), Path(f"out/e_{s.name}_{label}.log")
    drawn: list[list[int]] = []
    real_seed, real_sample = random.seed, random.sample

    def fixed_seed(_frozen: int) -> None:
        real_seed(SEED)

    def recording_sample(population: list[int], k: int) -> list[int]:
        picked = real_sample(population, k)
        drawn.append(picked)
        return picked

    argv = [script, str(EMPTY), str(s.stack), str(kp_path), str(eq_path), str(out_csv)]
    with (
        mock.patch("random.seed", fixed_seed),
        mock.patch("random.sample", recording_sample),
        mock.patch("sys.argv", argv),
        log.open("w") as handle,
        contextlib.redirect_stdout(handle),
    ):
        ns = runpy.run_path(script, run_name="__main__")
    return ns, drawn


def _longest_run(mask: np.ndarray) -> int:
    best = run = 0
    for flag in mask:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def _fires_consecutive(series: np.ndarray, *, i_ref: int, kp: dict[dt.date, float]) -> bool:
    for j in range(1, 6):
        i = i_ref - j
        if kp.get(FROZEN_D0 + dt.timedelta(days=i), 0) >= 4:
            continue
        base = series[i - 15 : i]
        med = np.median(base, 0)
        q1, q3 = np.percentile(base, [25, 75], 0)
        spread = 1.5 * (q3 - q1)
        if _longest_run(series[i] > med + spread) >= 6 or _longest_run(series[i] < med - spread) >= 6:
            return True
    return False


def _consecutive_side_test(ns: dict, *, drawn: list[list[int]]) -> tuple[list[bool], list[bool]]:
    scored = {row["time"] for row in ns["rows"]}
    events, controls = [], []
    picks = iter(drawn)
    for when, lat, lon, _mag, _place in ns["eqs"]:
        if when.isoformat() not in scored:
            continue
        series = ns["series"](lat, lon)
        events.append(_fires_consecutive(series, i_ref=(when.date() - FROZEN_D0).days, kp=ns["kp"]))
        for i in next(picks):
            if not np.isnan(series[i - LOOKBACK : i]).any():
                controls.append(_fires_consecutive(series, i_ref=i, kp=ns["kp"]))
    return events, controls


def _tail(hits: int, *, n: int, p: float) -> float:
    return sum(comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(hits, n + 1))


def _line(name: str, events: list[bool], controls: list[bool]) -> tuple[str, float, float, float]:
    hits, n, rate = sum(events), len(events), float(np.mean(controls))
    p = _tail(hits=hits, n=n, p=rate)
    print(f"{name:7s} {hits:3d}/{n} = {hits / n:.3f}  controls {rate:.3f} (n={len(controls)})  P {p:.4g}")
    return name, hits / n, rate, p


def _holm(tests: list[tuple[str, float, float, float]]) -> None:
    ordered = sorted(tests, key=lambda t: t[3])
    m, running = len(ordered), 0.0
    print(f"Holm across {m} secondaries, ordered")
    for rank, (name, _ev_rate, _ctrl_rate, p) in enumerate(ordered):
        running = max(running, min(1.0, (m - rank) * p))
        mark = "EXPLORATORY SURVIVOR" if running < HOLM_BAR else ""
        print(f"{name:7s} Holm P {running:.4g} {mark}")


def _exclusions(s: Stratum, *, ns: dict, shift: dt.timedelta) -> None:
    scored = {row["time"] for row in ns["rows"]}
    arr = ns["arr"]
    lower = s.first if s.name == "hourly" else REGISTERED_START
    for when, lat, _lon, mag, place in ns["eqs"]:
        real = when - shift
        day = real.date()
        if when.isoformat() in scored or not (lower <= day <= REGISTERED_END):
            continue
        i_ref = (day - s.first).days
        if i_ref >= arr.shape[0] or day > s.last_map:
            reason = "past the stratum's maps"
        elif abs(lat) > 85:
            reason = "latitude"
        elif i_ref < LOOKBACK:
            reason = "lookback before the stratum"
        elif np.isnan(arr[i_ref - 30 : i_ref, 0, 0, 0]).any():
            reason = "gap within 30 days"
        else:
            reason = "gap only in days -57..-31"
        print(f"excluded {day} M{mag} {place}: {reason}")


def power() -> None:
    """Print each stratum's power for a +0.10 gap from catalogue counts and the discovery control rate."""
    with EQ.open() as src:
        days = [dt.date.fromisoformat(row["time"][:10]) for row in csv.DictReader(src)]
    for s in _strata():
        start = max(s.first + dt.timedelta(days=LOOKBACK), REGISTERED_START)
        n = sum(start <= d <= min(s.last_map, REGISTERED_END) for d in days)
        need = min(k for k in range(n + 1) if _tail(hits=k, n=n, p=DISCOVERY_CONTROL_RATE) < P_BAR)
        reach = _tail(hits=need, n=n, p=DISCOVERY_CONTROL_RATE + GAP_BAR)
        print(f"{s.name}: at most {n} events, firing needed {need}/{n}, power at +{GAP_BAR} {reach:.2f}")


def _score_stratum(s: Stratum) -> None:
    shift = FROZEN_D0 - s.first
    inputs = _shift_inputs(s=s, shift=shift)
    print(f"=== {s.name}: {s.first}..{s.last_map}, input dates shifted by {shift.days} days")
    frozen, drawn = _run_frozen(script="frozen/b_rules.py.frozen", s=s, inputs=inputs, label="b_rules")
    quiet, drawn_q = _run_frozen(script="frozen/c_quiet.py.frozen", s=s, inputs=inputs, label="c_quiet")
    shared = frozen["keys"]
    if drawn != drawn_q or any(frozen[d][k] != quiet[d][k] for k in shared for d in ("ev", "ct")):
        raise SystemExit("published_rules.py and c_quiet.py disagree on shared rows")
    last = max(dt.datetime.fromisoformat(r["time"]).date() for r in frozen["rows"]) - shift
    if last > REGISTERED_END:
        raise SystemExit(f"a discovery-set event was scored: {last}")
    print(f"control windows drawn {sum(map(len, drawn))}, kept {len(frozen['ct'][PRIMARY])}")
    _exclusions(s=s, ns=frozen, shift=shift)
    _, ev_rate, ctrl_rate, p = _line(PRIMARY, frozen["ev"][PRIMARY], frozen["ct"][PRIMARY])
    survives = p < P_BAR and ev_rate - ctrl_rate >= GAP_BAR
    print(
        f"decision: P<{P_BAR} {p < P_BAR}; gap {ev_rate - ctrl_rate:+.3f} >= {GAP_BAR} {ev_rate - ctrl_rate >= GAP_BAR}"
    )
    print("VERDICT LINE: " + ("claim survives" if survives else "null audit"))
    print("side tests, outside the decision rule and Holm:")
    _line(SIDE_N, quiet["ev"][SIDE_N], quiet["ct"][SIDE_N])
    _line(SIDE_C, *_consecutive_side_test(ns=frozen, drawn=drawn))
    _holm([_line(k, quiet["ev"][k], quiet["ct"][k]) for k in SECONDARY])


def score() -> None:
    """Score each stratum; the hourly stratum alone decides, the 2-hourly one is a declared sensitivity."""
    _check_pins()
    np.save(EMPTY, np.empty((0, 24, 71, 73), np.float32))
    for s in _strata():
        _score_stratum(s=s)


if __name__ == "__main__":
    {"stage": stage, "stack": stack, "power": power, "score": score}[sys.argv[1]]()
