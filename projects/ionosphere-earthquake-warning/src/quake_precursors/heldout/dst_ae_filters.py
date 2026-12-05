"""The papers' Dst and AE quiet-day filters on the held-out CODE strata: c_quiet.py runs pinned and unchanged under
heldout_run.py's harness, and a day failing a paper's Dst or AE bound gets a sentinel Kp or F10.7 in its input, so that
paper's variant drops it. Rule and line: probe.md, freeze of 2026-11-20.
Arguments: fetch|score   (fetch: OMNI2 hourly, 1998-2022)"""

import datetime as dt
import hashlib
import sys
from collections.abc import Callable
from math import comb
from pathlib import Path

import httpx

from quake_precursors.heldout.heldout_run import FROZEN_D0, PINS, Stratum, _run_frozen, _shift_inputs, _strata

OMNI = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{y}.dat"
RAW = Path("data/omni")
YEARS = range(1998, 2023)
C_QUIET = "frozen/c_quiet.py.frozen"
RULES = ("R1", "R2", "R3", "R4", "R5", "S2", "S3", "S4", "S5", "N4", "N6")
# paper: (c_quiet variant it rides on, sentinel field, day fails when) with daily min Dst and daily max AE in nT
FILTERS = {
    "Noto": ("+qN", "f107", lambda dst, ae: dst <= -50),
    "DTSF": ("+qD", "f107", lambda dst, ae: dst <= -30),
    "China": ("+qC", "kp", lambda dst, ae: dst <= -30 or ae >= 500),
}
DECIDING, REPLICATION = "hourly", "held"
HOLM_BAR, GAP_BAR, REP_BAR, LOW_CONTROL = 0.05, 0.10, 0.05, 0.30


def fetch() -> None:
    """Download OMNI2 hourly yearly files."""
    RAW.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=120, follow_redirects=True) as client:
        for y in YEARS:
            path = RAW / f"omni2_{y}.dat"
            if not path.exists():
                r = client.get(OMNI.format(y=y))
                r.raise_for_status()
                path.write_bytes(r.content)
    print(f"✅ OMNI2 years {len(YEARS)}")


def _daily() -> dict[dt.date, tuple[float, float]]:
    days: dict[dt.date, tuple[list[float], list[float]]] = {}
    for y in YEARS:
        for line in (RAW / f"omni2_{y}.dat").read_text().splitlines():
            f = line.split()
            day = dt.date(int(f[0]), 1, 1) + dt.timedelta(days=int(f[1]) - 1)
            dst, ae = float(f[40]), float(f[41])
            d = days.setdefault(day, ([], []))
            if dst != 99999:
                d[0].append(dst)
            if ae != 9999:
                d[1].append(ae)
    return {day: (min(d, default=0.0), max(a, default=0.0)) for day, (d, a) in days.items()}


def _sentinel(
    kp_path: Path, *, out: Path, s: Stratum, field: str, fails: Callable[[float, float], bool], daily: dict
) -> int:
    shift = FROZEN_D0 - s.first
    hit = 0
    with out.open("w") as handle:
        for line in kp_path.read_text().splitlines():
            f = line.split()
            day = dt.date(int(f[0]), int(f[1]), int(f[2])) - shift
            if fails(*daily.get(day, (0.0, 0.0))):
                hit += 1
                if field == "kp":
                    f[7:15] = ["9.000"] * 8
                else:
                    f[25] = "999.0"
            handle.write(" ".join(f) + "\n")
    return hit


def _p(ev: list[bool], *, ct: list[bool]) -> tuple[float, float, float]:
    n, h, rate = len(ev), sum(ev), sum(ct) / len(ct)
    return h / n, rate, sum(comb(n, j) * rate**j * (1 - rate) ** (n - j) for j in range(h, n + 1))


def score() -> None:
    """Run c_quiet.py once per paper and stratum with that paper's sentinel days, then apply the frozen line."""
    if hashlib.sha256(Path(C_QUIET).read_bytes()).hexdigest() != PINS[C_QUIET]:
        raise SystemExit(f"{C_QUIET} is off its pin")
    daily = _daily()
    lines: dict[str, dict[str, tuple[float, float, float]]] = {}
    for s in (x for x in _strata() if x.name in (DECIDING, REPLICATION)):
        kp_path, eq_path = _shift_inputs(s=s, shift=FROZEN_D0 - s.first)
        base_draw = None
        for paper, (variant, field, fails) in FILTERS.items():
            kp_out = Path(f"data/m_{s.name}_{paper}_kp.txt")
            hit = _sentinel(kp_path=kp_path, out=kp_out, s=s, field=field, fails=fails, daily=daily)
            ns, drawn = _run_frozen(script=C_QUIET, s=s, inputs=(kp_out, eq_path), label=f"m_{paper}")
            if base_draw is not None and drawn != base_draw:
                raise SystemExit("control draws differ between filter runs")
            base_draw = drawn
            print(f"{s.name} {paper}: {hit} days fail Dst/AE; events {len(ns['ev']['R1'])}")
            for r in RULES:
                key = r + variant
                lines.setdefault(s.name, {})[f"{r}+{paper}"] = _p(ns["ev"][key], ct=ns["ct"][key])
                if paper == "Noto":
                    ev, rate, p = _p(ns["ev"][r + "+q"], ct=ns["ct"][r + "+q"])
                    print(f"  unchanged {r}+q: {ev:.3f} vs {rate:.3f}, P {p:.3f}")
    dec = sorted(lines[DECIDING].items(), key=lambda kv: kv[1][2])
    m = len(dec)
    print(f"{'test':10s} event control P(hourly) Holm  P(2-hourly) gap(2-hourly)")
    alive = True
    for i, (k, (ev, rate, p)) in enumerate(dec):
        holm = alive and p < HOLM_BAR / (m - i)
        alive = holm
        rev, rrate, rp = lines[REPLICATION][k]
        passes = holm and ev - rate >= GAP_BAR and rp < REP_BAR and rev > rrate
        low = " control<0.30" if rate < LOW_CONTROL else ""
        print(
            f"{k:10s} {ev:.3f} {rate:.3f} {p:.4f} {holm!s:5s} {rp:.4f} "
            f"{rev - rrate:+.3f}{' PASS' if passes else ''}{low}"
        )


if __name__ == "__main__":
    {"fetch": fetch, "score": score}[sys.argv[1]]()
