"""Post-hoc, exploratory: do the frozen fixed-depletion side rules still fire more before the 2025-26 targets once
controls share the event's season, 27-day F10.7 and quiet-day count, or its 2025-26 era? Rules run from the frozen
c_quiet definitions in the confirm frame; designs as heldout/referee.py. Reads dl/confirm/ as confirm_run.py left it.
Arguments: none (from the probe folder)"""

import datetime as dt
import random
import sys
from pathlib import Path
from unittest import mock

import numpy as np

from quake_precursors.heldout.confirm_run import _is_target
from quake_precursors.heldout.heldout_run import FROZEN_D0, _tail

ROOT = Path("dl/confirm")
FROZEN = Path("frozen/c_quiet.py.frozen")
KEYS = ("R1+q", "R4", "R4+q", "S4", "S4+q", "N4+qN")
DOY, F107_TOL, F107_DAYS, QUIET_DAYS = 30, 0.15, 27, 30  # as heldout/referee.py
ERA_FROM = dt.date(2025, 1, 1) - dt.date(2014, 10, 19)  # 2025-01-01 as an offset from the stack's first day
DRAWS, BOOT, SEED = 20, 5000, 20261207


# The frozen script runs up to its scoring loop only, with the stack memory-mapped and no empty-prefix copy.
def _definitions() -> dict:
    source = FROZEN.read_text()
    source = source[: source.index("ndays = arr.shape[0]")]
    real_load = np.load
    argv = [str(FROZEN), str(ROOT / "stack_full.npy"), str(ROOT / "empty.npy"), str(ROOT / "score_kp.txt"),
            str(ROOT / "score_eq.csv"), "/dev/null"]  # fmt: skip
    ns: dict = {"__name__": "__main__", "__file__": str(FROZEN)}
    with (
        mock.patch("sys.argv", argv),
        mock.patch("numpy.load", lambda f: real_load(f, mmap_mode="r")),
        mock.patch("numpy.concatenate", lambda arrays: arrays[-1]),
    ):
        exec(compile(source, str(FROZEN), "exec"), ns)
    return ns


def _bound(ev: np.ndarray, *, ct: np.ndarray) -> tuple[float, float]:
    idx = np.random.default_rng(SEED).integers(0, len(ev), (BOOT, len(ev)))
    gaps = ev[idx].mean(1) - ct[idx].mean(1)
    return float(np.percentile(gaps, 5)), float(np.percentile(gaps, 95))


def main() -> None:
    """Print, per rule and control design, events firing, control rate, one-sided P and a 90% bootstrap gap range."""
    ns = _definitions()
    arr, kp, d0, flags, series, gc = ns["arr"], ns["kp"], ns["D0"], ns["flags"], ns["series"], ns["gc"]
    if d0 != FROZEN_D0:
        sys.exit("frozen frame moved")
    ndays, need = arr.shape[0], ns["NEED"]
    days = [d0 + dt.timedelta(i) for i in range(ndays)]
    quiet = np.array([kp.get(d, (0, -1))[0] < 4 for d in days])
    flux = np.array([f if (f := kp.get(d, (0, -1))[1]) > 0 else np.nan for d in days])
    mean_f = np.array([np.nanmean(flux[max(0, i - F107_DAYS) : i]) if i else np.nan for i in range(ndays)])
    nquiet = np.array([quiet[i - QUIET_DAYS : i].sum() if i >= QUIET_DAYS else -1 for i in range(ndays)])
    yday = np.array([d.timetuple().tm_yday for d in days])
    era0 = ERA_FROM.days
    random.seed(SEED)
    designs = ("registered", "matched", "same era", "same era, matched F10.7")
    rows: dict[str, list[tuple[bool, float]]] = {f"{k} | {d}": [] for k in KEYS for d in designs}
    thin = dict.fromkeys(designs, 0)
    for t, la, lo, mag, _place in ns["eqs"]:
        if abs(la) > 85 or not _is_target({"time": t.isoformat(), "mag": mag}):
            continue
        s, i_ref = series(la, lo), (t.date() - d0).days
        f = flags(s, i_ref)
        if f is None:
            continue
        near = np.array([(e[0].date() - d0).days for e in ns["eqs"] if gc(la, lo, e[1], e[2]) <= 2000])
        idx = np.arange(need, ndays)
        cands = idx[np.all(np.abs(idx[:, None] - near[None, :]) > 30, axis=1)]
        dd = np.abs(yday[cands] - yday[i_ref])
        f0 = mean_f[i_ref]
        same_f = np.abs(mean_f[cands] - f0) <= F107_TOL * f0
        pools = {
            "registered": cands,
            "matched": cands[(np.minimum(dd, 365 - dd) <= DOY) & same_f & (nquiet[cands] == nquiet[i_ref])],
            "same era": cands[cands >= era0],
            "same era, matched F10.7": cands[(cands >= era0) & same_f],
        }
        for d, pool in pools.items():
            got = [g for i in random.sample(list(pool), min(DRAWS, len(pool))) if (g := flags(s, int(i)))]
            if len(got) < 5:
                thin[d] += 1
                continue
            for k in KEYS:
                rows[f"{k} | {d}"].append((bool(f[k][0]), float(np.mean([g[k][0] for g in got]))))
    print(f"events dropped for under 5 usable controls: {thin}")
    print("rule | design: events firing, mean control rate, one-sided binomial P, 90% bootstrap range of the gap")
    for name, r in rows.items():
        ev, ct = np.array([x[0] for x in r], float), np.array([x[1] for x in r])
        lo_g, hi_g = _bound(ev, ct=ct)
        p = _tail(int(ev.sum()), n=len(ev), p=float(ct.mean()))
        print(f"{name:34s} {int(ev.sum()):3d}/{len(ev)} = {ev.mean():.3f}  controls {ct.mean():.3f}  P {p:.3g}  "
              f"gap {ev.mean() - ct.mean():+.3f} [{lo_g:+.3f}, {hi_g:+.3f}]")  # fmt: skip


if __name__ == "__main__":
    main()
