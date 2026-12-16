"""Fold each culprit's, host's and planet-host control's Gaia DR4 G light curve at its KOI ephemeris (rule in probe.md).
`ids` maps the stars to DR4 and writes `out/dr4_epochs/ids.parquet` for `gaia_epoch_photometry.py fetch`; `score` reads
`out/dr4_epochs/epochs.parquet`, runs the off-phase null and the injections, and prints the frozen tallies.
Usage: gaia_epoch_fold.py ids|score CATALOGUE
"""

import csv
import json
import math
import sys
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from culprit_census.prior_work.gaia_variability_tables import FLAGS, _dr4_map, _hosts, _on, _periods, _read

TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
OUT = Path("out/dr4_epochs")
BKJD_FROM_GAIA = 2455197.5 - 2454833.0  # Gaia epoch time is BJD(TCB) - 2455197.5; Kepler's BKJD is BJD - 2454833
OFFSETS = np.concatenate([np.linspace(0.1, 0.4, 100), np.linspace(0.6, 0.9, 100)])[:199]
INJECTIONS = 20
S_MIN = 5.0
N_IN_MIN = 2
TESTABLE = 0.5
NULL_DEPTH_UNSEEN = 0.1
CLOSE_ARCSEC = 4.0


@dataclass(frozen=True, slots=True)
class Ephem:
    period: float
    t0: float
    dur_d: float
    sig_p: float
    sig_t0: float


def _ephemerides() -> dict[str, Ephem]:
    out = {}
    for r in _read(Path("dl/data/cumulative_ephem_err.csv")):
        out[r["kepoi_name"]] = Ephem(period=float(r["koi_period"]), t0=float(r["koi_time0bk"]),
                                     dur_d=float(r["koi_duration"]) / 24, sig_p=float(r["koi_period_err1"] or "nan"),
                                     sig_t0=float(r["koi_time0bk_err1"] or "nan"))  # fmt: skip
    return out


def _controls() -> list[dict]:
    with open("out/controls300.json") as fh:
        return [c for c in json.load(fh) if any(s["dist"] == 0.0 for s in c["srcs"])]  # hosts KBONUS-BKG resolved


def _control_host(c: dict) -> str:
    return next(s["gaia"].removeprefix("Gaia DR3 ") for s in c["srcs"] if s["dist"] == 0.0)


def ids(*, rows: list[dict[str, str]]) -> None:
    """Write the DR3-to-DR4 map for the planet-host controls and the DR4 ids of every star to fetch."""
    OUT.mkdir(parents=True, exist_ok=True)
    ctrl = sorted({_control_host(c) for c in _controls()})
    q = ("SELECT source_id, dr3_source_id, angular_distance, probable_match FROM gaiadr4.dr3_neighbourhood "
         f"WHERE dr3_source_id IN ({','.join(ctrl)})")  # fmt: skip
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}).encode()
    with urllib.request.urlopen(urllib.request.Request(TAP, data=data), timeout=600) as resp:
        (OUT / "controls_neighbourhood.csv").write_bytes(resp.read())
    dr4 = _dr4_map() | _map(OUT / "controls_neighbourhood.csv")
    hosts = _hosts()
    dr3 = {r["gaia_dr3"] for r in rows} | {hosts[r["koi"]] for r in rows if r["koi"] in hosts} | set(ctrl)
    want = sorted({int(dr4[d]) for d in dr3 if d in dr4})
    pq.write_table(pa.table({"source_id": pa.array(want, pa.int64())}), OUT / "ids.parquet")
    print(f"✅ {len(dr3)} DR3 ids, {len(want)} DR4 ids")


def _map(path: Path) -> dict[str, str]:
    best: dict[str, tuple[bool, float, str]] = {}
    for m in _read(path):
        key = (m["probable_match"].lower() == "true", -float(m["angular_distance"] or "inf"), m["source_id"])
        if m["dr3_source_id"] not in best or key > best[m["dr3_source_id"]]:
            best[m["dr3_source_id"]] = key
    return {dr3: key[2] for dr3, key in best.items()}


def _curves() -> dict[int, tuple[np.ndarray, np.ndarray]]:
    tb = pq.read_table(OUT / "epochs.parquet", columns=["source_id", "g_obs_time", "g_flux", "g_flux_error"])
    t, f = (tb[c].to_numpy(zero_copy_only=False).astype(float) for c in ("g_obs_time", "g_flux"))
    sid = tb["source_id"].to_numpy(zero_copy_only=False)
    ok = np.isfinite(t) & np.isfinite(f) & (f > 0)
    out = {}
    order = np.argsort(sid[ok], kind="stable")
    s, tt, ff = sid[ok][order], t[ok][order], f[ok][order]
    cuts = np.flatnonzero(np.diff(s)) + 1
    for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(s)], strict=True):
        out[int(s[a])] = (tt[a:b] + BKJD_FROM_GAIA, ff[a:b] / np.median(ff[a:b]))
    return out


def _stat(*, t: np.ndarray, f: np.ndarray, e: Ephem, shift: float) -> tuple[float, int]:
    dt = (t - e.t0 - shift * e.period + 0.5 * e.period) % e.period - 0.5 * e.period
    inside = np.abs(dt) <= e.dur_d / 2
    n_in = int(inside.sum())
    if n_in < N_IN_MIN or (~inside).sum() < 10:
        return -math.inf, n_in
    out = f[~inside]
    med = np.median(out)
    sig = 1.4826 * np.median(np.abs(out - med))
    return float((med - f[inside].mean()) / (sig / math.sqrt(n_in))) if sig > 0 else -math.inf, n_in


def _detected(*, t: np.ndarray, f: np.ndarray, e: Ephem) -> tuple[bool, float, int]:
    s, n_in = _stat(t=t, f=f, e=e, shift=0.0)
    off = [_stat(t=t, f=f, e=e, shift=u)[0] for u in OFFSETS]
    return s >= S_MIN and s > max(off), s, n_in


def _recovery(*, t: np.ndarray, f: np.ndarray, e: Ephem, depth_ppm: float, seed: int) -> float:
    real = (t - e.t0) % e.period
    keep = np.minimum(real, e.period - real) > e.dur_d
    keep &= np.abs(real - e.period / 2) > e.dur_d  # the real eclipse and its secondary stay out of the trials
    t, f = t[keep], f[keep]
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(INJECTIONS):
        u = rng.choice(OFFSETS)
        dt = (t - e.t0 - u * e.period + 0.5 * e.period) % e.period - 0.5 * e.period
        fi = np.where(np.abs(dt) <= e.dur_d / 2, f * (1 - depth_ppm * 1e-6), f)
        moved = Ephem(period=e.period, t0=e.t0 + u * e.period, dur_d=e.dur_d, sig_p=e.sig_p, sig_t0=e.sig_t0)
        hits += _detected(t=t, f=fi, e=moved)[0]
    return hits / INJECTIONS


def _foldable(*, t: np.ndarray, e: Ephem) -> bool:
    n = (np.mean(t) - e.t0) / e.period
    sig = math.hypot(e.sig_t0, n * e.sig_p)
    return math.isfinite(sig) and 3 * sig <= e.dur_d / 4


@dataclass(frozen=True, slots=True)
class Star:
    status: str  # unmapped | no-epochs | unfoldable | untestable | detected | clean
    s: float
    n_in: int
    recovery: float


def _judge(*, curves: dict, sid: str | None, e: Ephem, depth_ppm: float, seed: int) -> Star:
    if sid is None:
        return Star(status="unmapped", s=math.nan, n_in=0, recovery=math.nan)
    if int(sid) not in curves:
        return Star(status="no-epochs", s=math.nan, n_in=0, recovery=math.nan)
    t, f = curves[int(sid)]
    if not _foldable(t=t, e=e):
        return Star(status="unfoldable", s=math.nan, n_in=0, recovery=math.nan)
    hit, s, n_in = _detected(t=t, f=f, e=e)
    rec = _recovery(t=t, f=f, e=e, depth_ppm=depth_ppm, seed=seed)
    if hit:
        return Star(status="detected", s=s, n_in=n_in, recovery=rec)
    return Star(status="clean" if rec >= TESTABLE else "untestable", s=s, n_in=n_in, recovery=rec)


def score(*, rows: list[dict[str, str]]) -> None:
    """Print the planet-host null, the positive control, then culprit and host tallies by group."""
    curves, eph, hosts = _curves(), _ephemerides(), _hosts()
    dr4 = _dr4_map() | _map(OUT / "controls_neighbourhood.csv")
    gaia_p = _periods()
    times = np.concatenate([t for t, _ in curves.values()]) - BKJD_FROM_GAIA
    print(f"epochs: {len(curves)} stars, g_obs_time {times.min():.1f} to {times.max():.1f} (Gaia days)")

    null = [_judge(curves=curves, sid=dr4.get(_control_host(c)), e=eph[c["koi"]], depth_ppm=c["koi_depth"], seed=i)
            for i, c in enumerate(_controls())]  # fmt: skip
    unseen = [s for s in null if s.status in ("detected", "clean", "untestable") and s.recovery < NULL_DEPTH_UNSEEN]
    fa = sum(s.status == "detected" for s in unseen)
    print(f"planet-host null: {len(null)} hosts, {len(unseen)} whose transit Gaia cannot see; {fa} detected "
          f"({fa / max(len(unseen), 1):.3f}; void above 0.02)")  # fmt: skip
    seen = [s for s in null if s.recovery >= TESTABLE]
    print(
        f"  planet hosts whose transit Gaia should see: {len(seen)}, detected {sum(s.status == 'detected' for s in seen)}"
    )

    res = []
    for i, r in enumerate(rows):
        e = eph[r["koi"]]
        cul = _judge(curves=curves, sid=dr4.get(r["gaia_dr3"]), e=e, depth_ppm=float(r["culprit_depth_ppm"]), seed=i)
        hst = _judge(curves=curves, sid=dr4.get(hosts.get(r["koi"], "")), e=e, depth_ppm=float(r["koi_depth_ppm"]),
                     seed=10_000 + i)  # fmt: skip
        matched = _on(gaia=gaia_p.get(dr4.get(r["gaia_dr3"], ""), []), koi=float(r["period_d"]))
        res.append((r, cul, hst, matched))

    pos = [(c, h) for r, c, h, m in res if m and c.status in ("detected", "clean")]
    k = sum(c.status == "detected" for c, _ in pos)
    print(f"positive control (Gaia period on the KOI's): {k} of {len(pos)} testable detected "
          f"({k / max(len(pos), 1):.2f}; void below 0.60)")  # fmt: skip

    groups = {
        "all": res,
        "unflagged": [x for x in res if all(x[0][f] in ("", "0") for f in FLAGS)],
        "no Gaia period": [x for x in res if not x[3]],
        f"within {CLOSE_ARCSEC:g} arcsec": [x for x in res if float(x[0]["sep_arcsec"]) < CLOSE_ARCSEC],
        f"beyond {CLOSE_ARCSEC:g} arcsec": [x for x in res if float(x[0]["sep_arcsec"]) >= CLOSE_ARCSEC],
        "Gaia-only culprit": [x for x in res if x[0]["culprit"].startswith("gaia-")],
        "KIC culprit": [x for x in res if not x[0]["culprit"].startswith("gaia-")],
    }
    for name, g in groups.items():
        tc = [x for x in g if x[1].status in ("detected", "clean")]
        th = [x for x in g if x[2].status in ("detected", "clean")]
        cd = sum(x[1].status == "detected" for x in tc)
        hd = sum(x[2].status == "detected" for x in th)
        conf = sum(x[1].status == "detected" and x[2].status != "detected" for x in g)
        contra = sum(x[2].status == "detected" and x[1].status == "clean" for x in g)
        print(f"{name}: {len(g)} KOIs; culprits testable {len(tc)}, detected {cd} ({cd / max(len(tc), 1):.2f}); "
              f"hosts testable {len(th)}, detected {hd}; confirmed {conf}, contradicted {contra}")  # fmt: skip
    print(
        f"statuses: culprit {dict(Counter(x[1].status for x in res))}, host {dict(Counter(x[2].status for x in res))}"
    )
    with (OUT / "fold.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["koi", "sep_arcsec", "gaia_period_match", "culprit_status", "culprit_s", "culprit_n_in",
                    "culprit_recovery", "host_status", "host_s", "host_n_in", "host_recovery"])  # fmt: skip
        for r, c, h, m in res:
            w.writerow([r["koi"], r["sep_arcsec"], int(m), c.status, f"{c.s:.2f}", c.n_in, f"{c.recovery:.2f}",
                        h.status, f"{h.s:.2f}", h.n_in, f"{h.recovery:.2f}"])  # fmt: skip


def main() -> None:
    """Run the named step on the catalogue."""
    rows = _read(Path(sys.argv[2]))
    {"ids": ids, "score": score}[sys.argv[1]](rows=rows)


if __name__ == "__main__":
    main()
