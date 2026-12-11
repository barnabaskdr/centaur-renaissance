"""Field-blocked intervals for the note's ring-level tests of sections 3, 4 and 6: the shrub-layer fit, score-matched
controls, the rival-cause deposit splits and the stand shares, each resampling ring fields (rings within LINK_KM, controls in
their ring's field) instead of rings. Rule and lines: docs/cause.md's freeze of 2026-12-08. Run from the data folder:
uv run python -m boreal_rings.dome_tests.field_blocked_ring_tests"""

import csv
import math
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import theilslopes

from boreal_rings.cause_tests import annular_trough_profiles as trough
from boreal_rings.dome_tests.field_blocked_dome_shape import LINK_KM, _fields
from boreal_rings.referee.cold_read_checks import _profile
from boreal_rings.referee.dome_classification_check import _dome, pairs
from boreal_rings.ring_set.ring_control_circles import rings

BOOT, SEED = 10_000, 20261212
MIN_DOME = 0.05  # metres; the rival-cause scaling fit takes rings domed above this, as frozen on 2026-12-04
MATCHED = "results/dome-matched-rings.csv"  # matched domes with ring ids, profiled once (online) and then reread
Stat = Callable[[np.ndarray], float]


def _key(r: dict) -> tuple:
    return r["kind"], r["ring"], round(float(r["lat"]), 5), round(float(r["lon"]), 5)


def _ring(r: dict) -> bool:
    return r["kind"] == "ring"


def _b(r: dict) -> np.ndarray:
    return np.array([float(r[k]) for k in r if k.startswith("b")])


def _dm(r: dict) -> float:
    return float(_b(r)[0] - _b(r)[-1])  # rival_causes.py's dome: interior minus outside median


def _rim(r: dict) -> float:
    b = _b(r)
    return float(np.nanmax(b[14:26]) - max(b[0], b[-1]))  # rival_causes.py's R1: rim over the higher side


def _klass(dep: str) -> str:
    return "7E" if dep.startswith("7E") else "7T" if dep.startswith("7T") else "mineral" if dep else ""


# Centre (0-0.20 R) minus outside (1.40-1.80 R) median, as referee/stand_referee_checks.py reads section 6's dome.
def _stand_dome(r: dict) -> float:
    c = [float(r[f"b{x / 100:.2f}"]) for x in range(0, 25, 5) if r[f"b{x / 100:.2f}"]]
    o = [float(r[f"b{x / 100:.2f}"]) for x in range(140, 185, 5) if r[f"b{x / 100:.2f}"]]
    return float(np.nanmedian(c) - np.nanmedian(o)) if c and o else math.nan


def _matched() -> list[dict]:
    if not os.path.exists(MATCHED):
        idx = {(r["lat"], r["lon"]): i for i, r in enumerate(rings())}
        ps, urls = pairs(), trough._items()
        rows = [("ring", idx[(r["lat"], r["lon"])], r) for r, _ in ps]
        rows += [("control", idx[(r["lat"], r["lon"])], c) for r, cs in ps for c in cs]
        with ThreadPoolExecutor(16) as ex:
            domes = list(ex.map(lambda t: _dome(_profile(t[2], urls=urls)), rows))
        with open(MATCHED, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["kind", "ring", "dome"])
            w.writerows([k, i, d] for (k, i, _), d in zip(rows, domes, strict=True))
    return [r for r in csv.DictReader(open(MATCHED)) if np.isfinite(float(r["dome"]))]


class Fields:
    """Rows grouped by ring field, resampled as whole fields with one shared draw per resample."""

    def __init__(self, field: dict[str, int]) -> None:
        self.field, self.ids = field, sorted(set(field.values()))
        self.draws = np.random.default_rng(SEED).integers(0, len(self.ids), (BOOT, len(self.ids)))

    def split(self, rows: list[dict], *, val: Callable[[dict], float]) -> list[np.ndarray]:
        """Group each row's value by its ring's field, in field order."""
        out: dict[int, list[float]] = {f: [] for f in self.ids}
        for r in rows:
            if r["ring"] in self.field and np.isfinite(v := val(r)):
                out[self.field[r["ring"]]].append(v)
        return [np.array(out[f]) for f in self.ids]

    def interval(self, stat: Stat) -> tuple[float, float, float]:
        """Return the statistic on all fields and its field-bootstrap 95% interval."""
        b = np.array([stat(p) for p in self.draws])
        b = b[np.isfinite(b)]
        return stat(np.arange(len(self.ids))), *np.percentile(b, [2.5, 97.5])


def _cat(groups: list[np.ndarray], *, pick: np.ndarray) -> np.ndarray:
    return np.concatenate([groups[k] for k in pick])


def _diff(a: list[np.ndarray], *, b: list[np.ndarray], f: Callable = np.median) -> Stat:
    def stat(p: np.ndarray) -> float:
        x, y = _cat(a, pick=p), _cat(b, pick=p)
        return float(f(x) - f(y)) if len(x) and len(y) else math.nan

    return stat


def _report(name: str, *, est: tuple[float, float, float], unit: float, fmt: str, line: str | None, ok: bool) -> None:
    e, lo, hi = (v * unit for v in est)
    tail = f": {'holds' if ok else 'does not hold'} ({line})" if line else " (no line)"
    print(f"{name}: {e:{fmt}}, field 95% {lo:{fmt}} to {hi:{fmt}}{tail}")


def main() -> None:
    """Print every test's estimate and field interval against its frozen line."""
    prof = list(csv.DictReader(open("data/trough.csv")))
    where = {r["ring"]: (float(r["lat"]), float(r["lon"])) for r in prof if r["kind"] == "ring"}
    ids = sorted(where)
    lat, lon = np.array([where[i][0] for i in ids]), np.array([where[i][1] for i in ids])
    fx = Fields(dict(zip(ids, _fields(lat, lon=lon, km=LINK_KM).tolist(), strict=True)))
    sizes = np.bincount(list(fx.field.values()))
    print(f"{len(fx.ids)} fields linked within {LINK_KM:g} km over {len(ids)} rings; largest {sizes.max()} rings")
    rs, cs = [r for r in prof if _ring(r)], [r for r in prof if not _ring(r)]

    shrub = [r for r in csv.DictReader(open("results/shrub-layer.csv")) if np.isfinite(float(r["dome"]))]
    sr, sc = [r for r in shrub if _ring(r)], [r for r in shrub if not _ring(r)]
    cols = [lambda r, k=k: float(r[k]) for k in ("dome", "d_shrub", "d_height")]
    rx, cx = ([fx.split(rows, val=c) for c in cols] for rows in (sr, sc))

    def resid(p: np.ndarray) -> float:
        y, s, h = (_cat(g, pick=p) for g in cx)
        coef = np.linalg.lstsq(np.column_stack([np.ones(len(y)), s, h]), y, rcond=None)[0]
        ry, rsh, rh = (_cat(g, pick=p) for g in rx)
        return float(np.median(ry - coef @ [np.ones(len(ry)), rsh, rh]) - np.median(y - coef @ [np.ones(len(y)), s, h]))

    est = fx.interval(resid)
    _report("shrub fit: ring minus control median residual, cm", est=est, unit=100, fmt="+.1f", line="lower > 0",
            ok=est[1] > 0)  # fmt: skip

    m = _matched()
    mr = fx.split([r for r in m if _ring(r)], val=lambda r: float(r["dome"]))
    est = fx.interval(_diff(mr, b=fx.split([r for r in m if not _ring(r)], val=lambda r: float(r["dome"]))))
    _report("score-matched controls: ring minus control median dome, cm", est=est, unit=100, fmt="+.1f",
            line="lower > 0", ok=est[1] > 0)  # fmt: skip

    est = fx.interval(_diff(fx.split(rs, val=_rim), b=fx.split(cs, val=_rim)))
    _report("R1 rim: ring minus control median, cm", est=est, unit=100, fmt="+.1f", line="raised rim if lower > 0",
            ok=est[1] > 0)  # fmt: skip

    eco = {_key(r): r for r in csv.DictReader(open("data/ecoforest.csv"))}
    dep = {k: _klass(a["DEP_SUR"]) for k, a in eco.items()}
    on = {g: (fx.split([r for r in rs if dep.get(_key(r)) == g], val=_dm),
              fx.split([r for r in cs if dep.get(_key(r)) == g], val=_dm)) for g in ("7E", "7T", "mineral")}  # fmt: skip
    for g, (a, c) in on.items():
        est = fx.interval(_diff(a, b=c))
        _report(f"R2 dome on {g}: ring minus same-class control median, cm", est=est, unit=100, fmt="+.1f",
                line="lower > 0", ok=est[1] > 0)  # fmt: skip
    est = fx.interval(_diff(on["7E"][0], b=on["mineral"][0]))
    _report("R3 rings on thick peat minus rings on mineral ground, median dome, cm", est=est, unit=100, fmt="+.1f",
            line="thick peat higher if lower > 0", ok=est[1] > 0)  # fmt: skip

    lx = fx.split([r for r in rs if _dm(r) > MIN_DOME], val=lambda r: math.log(float(r["d"])))
    ly = fx.split([r for r in rs if _dm(r) > MIN_DOME], val=lambda r: math.log(_dm(r)))
    est = fx.interval(lambda p: float(theilslopes(_cat(ly, pick=p), _cat(lx, pick=p))[0]))
    _report("R4 Theil slope of log dome on log diameter", est=est, unit=1, fmt=".2f", line="mound-consistent if lower > 0 "
            "and lower <= 1 <= upper", ok=est[1] > 0 and est[1] <= 1 <= est[2])  # fmt: skip

    rows = [a for a in eco.values() if a["ring"] in fx.field]
    er, ec = [a for a in rows if _ring(a)], [a for a in rows if not _ring(a)]
    shares = {
        "black spruce group": (lambda a: a["GR_ESS"].startswith("EN"), "lower > 0", lambda e: e[1] > 0),
        "non-forest land": (lambda a: bool(a["CO_TER"]), "upper < 0", lambda e: e[2] < 0),
        "120-year age class": (lambda a: a["CL_AGE"] == "120", "lower > 0", lambda e: e[1] > 0),
    }
    for name, (f, line, ok) in shares.items():
        est = fx.interval(_diff(fx.split(er, val=lambda a, f=f: float(f(a))),
                                b=fx.split(ec, val=lambda a, f=f: float(f(a))), f=np.mean))  # fmt: skip
        _report(f"stand share {name}: ring minus control", est=est, unit=1, fmt="+.3f", line=line, ok=ok(est))

    eco4 = {(a["kind"], round(float(a["lat"]), 4), round(float(a["lon"]), 4)): a for a in eco.values()}
    stand = {
        "black spruce": lambda a: a["GR_ESS"].startswith("EN"),
        "non-forest": lambda a: bool(a["CO_TER"]),
        "other forest": lambda a: not a["GR_ESS"].startswith("EN") and not a["CO_TER"],
    }
    for name, f in stand.items():
        inn = [r for r in prof if (a := eco4.get((r["kind"], round(float(r["lat"]), 4), round(float(r["lon"]), 4))))
               and f(a)]  # fmt: skip
        est = fx.interval(_diff(fx.split([r for r in inn if _ring(r)], val=_stand_dome),
                                b=fx.split([r for r in inn if not _ring(r)], val=_stand_dome)))  # fmt: skip
        _report(f"dome on {name}: ring minus same-stand control median, cm", est=est, unit=100, fmt="+.1f",
                line="lower > 0", ok=est[1] > 0)  # fmt: skip


if __name__ == "__main__":
    main()
