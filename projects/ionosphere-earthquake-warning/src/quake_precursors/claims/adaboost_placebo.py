"""Placebo-label test of the 2026 AdaBoost claim (probe.md, "Placebo-label test"): rebuild its 3-class design on CODE
maps at its 12 stations per quake, then swap the pre-quake days for 3 random consecutive days. If random days score as
well under its stratified 10-fold CV, that accuracy does not measure a precursor. Leave-one-day-out CV is the side read.
Arguments: [DRAWS]   (from the probe folder; writes out/g_placebo.log; DRAWS below 200 only to dry-run)"""

import csv
import datetime as dt
import sys
from concurrent.futures import ProcessPoolExecutor
from math import asin, cos, radians, sin, sqrt
from pathlib import Path

import numpy as np
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

SEED, DRAWS = 19982026, 200
H0, A0 = dt.date(2014, 10, 19), dt.date(2023, 1, 1)  # first days of data/stack_hourly.npy and data/gim_2023_2025.npy
A_LAST = dt.date(2025, 12, 31)
QUIET, STORM = dt.date(2022, 2, 17), dt.date(2023, 4, 23)  # the paper's Table 3 classes 0 and 1, shared by all quakes
STATIONS = {
    "ADN2": (36.79, 35.32), "ADY1": (37.57, 38.26), "ARPK": (39.02, 38.29), "AYD1": (37.50, 27.50),
    "AYVL": (39.18, 26.41), "BALK": (39.38, 27.53), "BAN1": (40.20, 27.58), "BING": (38.53, 40.30),
    "CESM": (38.18, 26.22), "DEI1": (39.03, 28.39), "DIDI": (37.22, 27.16), "DIYB": (37.57, 40.11),
    "EKZ1": (37.87, 37.18), "ELAZ": (38.45, 39.25), "ERGN": (38.08, 39.75), "FEEK": (37.62, 35.91),
    "ANTE": (36.88, 37.37), "HAT2": (36.01, 36.14), "IZMI": (38.23, 27.04), "MAR1": (37.40, 36.86),
    "KIKA": (39.06, 27.40), "KLS1": (36.52, 37.12), "MLY1": (38.15, 38.31), "MUG1": (37.12, 28.21),
    "SALH": (38.28, 29.07), "TNCE": (39.06, 39.32), "YENC": (39.56, 27.14),
}  # fmt: skip
SOUTH_EAST = ["ADN2", "ADY1", "EKZ1", "ELAZ", "HAT2", "MAR1", "MLY1", "ONIY"]
STATIONS["ONIY"] = (36.91, 36.25)
QUAKES = {  # name: pre-quake class start (Table 3), epicentre (Table 1), its 12 stations (Table 2)
    "E1 Elazig 2020": (dt.date(2020, 1, 21), (38.37, 39.10), [*SOUTH_EAST, "ARPK", "BING", "DIYB", "TNCE"]),
    "E2 Izmir 2020": (
        dt.date(2020, 10, 27),
        (37.89, 26.79),
        ["AYD1", "AYVL", "BALK", "BAN1", "CESM", "DEI1", "DIDI", "IZMI", "KIKA", "MUG1", "SALH", "YENC"],
    ),
    "E3 Kahramanmaras 2023": (dt.date(2023, 2, 3), (37.11, 37.11), [*SOUTH_EAST, "ERGN", "FEEK", "ANTE", "KLS1"]),
}
NEAR_KM, GAP_DAYS = 2000, 30


def _km(a: tuple[float, float], *, b: tuple[float, float]) -> float:
    la1, lo1, la2, lo2 = map(radians, (*a, *b))
    return 12742 * asin(sqrt(sin((la2 - la1) / 2) ** 2 + cos(la1) * cos(la2) * sin((lo2 - lo1) / 2) ** 2))


def _maps() -> tuple[np.ndarray, np.ndarray]:
    return np.load("data/stack_hourly.npy", mmap_mode="r"), np.load("data/gim_2023_2025.npy", mmap_mode="r")


def _day(maps: tuple[np.ndarray, np.ndarray], *, day: dt.date) -> np.ndarray:
    hourly, later = maps
    return np.asarray(later[(day - A0).days] if day >= A0 else hourly[(day - H0).days])


def _station_series(grid: np.ndarray, lat: float, lon: float) -> np.ndarray:
    r, c = (87.5 - lat) / 2.5, (lon + 180) / 5
    r0, c0 = int(r), int(c)
    fr, fc = r - r0, c - c0
    g = grid[:, r0 : r0 + 2, c0 : c0 + 2]
    return (1 - fr) * ((1 - fc) * g[:, 0, 0] + fc * g[:, 0, 1]) + fr * ((1 - fc) * g[:, 1, 0] + fc * g[:, 1, 1])


def _dataset(maps: tuple, *, starts: tuple[dt.date, dt.date, dt.date], names: list[str]) -> tuple:
    x, y, day_id = [], [], []
    for label, start in enumerate(starts):
        for k in range(3):
            grid = _day(maps, day=start + dt.timedelta(days=k))
            if np.isnan(grid).any():
                raise ValueError(f"{start + dt.timedelta(days=k)} has no full map")
            for name in names:
                x.append(_station_series(grid, *STATIONS[name]))
                y.append(label)
                day_id.append(label * 3 + k)
    return np.array(x), np.array(y), np.array(day_id)


def _cv(x: np.ndarray, *, y: np.ndarray, splits, seed: int) -> tuple[float, float]:
    pred = np.empty_like(y)
    for train, test in splits:
        mu, sd = x[train].mean(0), x[train].std(0) + 1e-9  # z-score refitted on the training folds, as in the paper
        tree = DecisionTreeClassifier(max_leaf_nodes=21, random_state=seed)
        model = AdaBoostClassifier(estimator=tree, n_estimators=100, learning_rate=1.0, random_state=seed)
        model.fit((x[train] - mu) / sd, y[train])
        pred[test] = model.predict((x[test] - mu) / sd)
    return float(accuracy_score(y, pred)), float(cohen_kappa_score(y, pred))


def _score(args: tuple[dt.date, list[str], int]) -> tuple[float, float, float, float]:
    pre, names, seed = args
    x, y, day_id = _dataset(_maps(), starts=(QUIET, STORM, pre), names=names)
    strat = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed).split(x, y)
    return (
        *_cv(x, y=y, splits=strat, seed=seed),
        *_cv(x, y=y, splits=LeaveOneGroupOut().split(x, y, day_id), seed=seed),
    )


def _m7() -> list[tuple[dt.date, tuple[float, float]]]:
    out = []
    for path in ("data/usgs_m7_heldout.csv", "data/usgs_m7_2023_2025.csv"):
        with Path(path).open() as src:
            out += [
                (dt.date.fromisoformat(r["time"][:10]), (float(r["latitude"]), float(r["longitude"])))
                for r in csv.DictReader(src)
            ]
    return out


def _placebo_starts(pre: dt.date, *, epi: tuple[float, float], rng: np.random.Generator, n: int) -> list[dt.date]:
    near = [pre + dt.timedelta(days=3)] + [
        d for d, where in _m7() if _km(epi, b=where) <= NEAR_KM
    ]  # the quake itself is M6.7-7.0
    days = [H0 + dt.timedelta(days=i) for i in range((A_LAST - H0).days - 1)]
    hourly, later = _maps()
    full = {H0 + dt.timedelta(days=int(i)) for i in np.flatnonzero(~np.isnan(hourly).any(axis=(1, 2, 3)))}
    full |= {A0 + dt.timedelta(days=int(i)) for i in np.flatnonzero(~np.isnan(later).any(axis=(1, 2, 3)))}
    taken = {QUIET + dt.timedelta(days=k) for k in range(3)} | {STORM + dt.timedelta(days=k) for k in range(3)}
    ok = [
        d for d in days
        if {d + dt.timedelta(days=k) for k in range(3)} <= full
        and all(abs((d + dt.timedelta(days=k) - q).days) > GAP_DAYS for q in near for k in range(3))
        and not taken & {d + dt.timedelta(days=k) for k in range(3)}
    ]  # fmt: skip
    return [ok[i] for i in rng.choice(len(ok), size=n, replace=False)]


def main() -> None:
    """Score the real labels and the placebo draws per quake and apply the frozen rule."""
    draws = int(sys.argv[1]) if len(sys.argv) > 1 else DRAWS
    rng = np.random.default_rng(SEED)
    lines = [f"draws {draws} per quake; seed {SEED}; features 12 stations x 24 hourly CODE values"]
    for name, (pre, epi, names) in QUAKES.items():
        starts = _placebo_starts(pre, epi=epi, rng=rng, n=draws)
        with ProcessPoolExecutor(10) as pool:
            got = list(
                pool.map(_score, [(pre, names, SEED), *((s, names, SEED + i + 1) for i, s in enumerate(starts))])
            )
        real, fake = got[0], np.array(got[1:])
        q95 = np.quantile(fake, 0.95, axis=0)
        share = (fake[:, 0] >= real[0]).mean()
        verdict = (
            "separates pre-quake days" if real[0] > q95[0] else "does not separate pre-quake days from random days"
        )
        lines += [
            f"{name}: real strat acc {real[0]:.3f} kappa {real[1]:.3f}; "
            f"leave-one-day-out acc {real[2]:.3f} kappa {real[3]:.3f}",
            f"  placebo strat acc median {np.median(fake[:, 0]):.3f} 95th {q95[0]:.3f}; "
            f"kappa median {np.median(fake[:, 1]):.3f}"
            f"; leave-one-day-out acc median {np.median(fake[:, 2]):.3f} 95th {q95[2]:.3f}",
            f"  placebo strat acc at or above real in {share:.3f} of draws; {verdict}",
        ]
        print("\n".join(lines[-3:]), flush=True)
    Path("out/g_placebo.log" if draws == DRAWS else "out/g_placebo_dry.log").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
