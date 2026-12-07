"""Repeat-eclipse watch on 6733428488637673984, February 2027 to January 2028, frozen in docs/cause.md on 2026-12-07
before any 2027 point is read: ASAS-SN g and ATLAS o and c forced photometry against field comparisons, called per survey.
Usage: repeat_eclipse_watch.py OUT_DIR [END_MJD]   (ATLAS needs ATLAS_FORCEDPHOT_TOKEN; OUT_DIR keeps each run's tables,
named by fetch date; END_MJD defaults to today, capped at the window's end)"""

import csv
import math
import os
import statistics as st
import sys
import time
from datetime import UTC, date, datetime
from pathlib import Path

import httpx

from neowise_collisions.eclipse_2017.occultation_repeat_limits import INGRESS, NORMAL

SOURCE, RA, DEC, G = 6733428488637673984, 278.2758, -36.1203, 13.37
WATCH = (61437.0, 61801.0)  # 2027-02-01 to 2028-01-31
BASE = (60310.0, 61437.0)  # 2024-01-01 to the window: each band's level and scatter
DIM, DIM_SIG = 0.4, 5.0  # an eclipse point: flux at most 40% of the level (1 mag) and this many sigma under it
PART, PART_SIG = 0.76, 3.0  # a partial point (0.3 mag), for the ingress alert only
SPAN_D, ALERT_D, MATCH_D = 120.0, 15.0, 2.0
COMP_R, COMP_DG, ISOLATE = (1 / 60, 15 / 60), 0.5, 10 / 3600  # comparison ring (deg), G match, neighbour-free radius
N_ASASSN, N_ATLAS, MIN_BASE = 6, 3, 20
JD_MJD = 2400000.5
GAIA = "https://gea.esac.esa.int/tap-server/tap/sync"
ASASSN = "https://asassn-v3.ifa.hawaii.edu/v3/stars/Gaia%20DR3%20{}/lc"
ATLAS = "https://fallingstar-data.com/forcedphot/queue/"
ZTF = "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves"

type Point = tuple[float, float, float]  # MJD, flux, flux error (any unit, one per band)


def _comparisons() -> list[tuple[int, float, float]]:
    q = (f"SELECT source_id, ra, dec, phot_g_mean_mag FROM gaiadr3.gaia_source WHERE phot_g_mean_mag < {G + 4} AND "
         f"1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {RA}, {DEC}, {COMP_R[1] + ISOLATE}))")  # fmt: skip
    r = httpx.get(GAIA, params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}, timeout=180)
    r.raise_for_status()
    stars = [(int(x["source_id"]), float(x["ra"]), float(x["dec"]), float(x["phot_g_mean_mag"]))
             for x in csv.DictReader(r.text.splitlines())]  # fmt: skip

    def sep(*, a: tuple, b: tuple) -> float:
        return math.hypot((a[1] - b[1]) * math.cos(math.radians(DEC)), a[2] - b[2])

    me = (SOURCE, RA, DEC, G)
    picks = [s for s in stars if COMP_R[0] <= sep(a=s, b=me) <= COMP_R[1] and abs(s[3] - G) <= COMP_DG
             and not any(o[0] != s[0] and sep(a=o, b=s) < ISOLATE and o[3] < s[3] + 4 for o in stars)]  # fmt: skip
    return [(s[0], s[1], s[2]) for s in sorted(picks, key=lambda s: sep(a=s, b=me))]


def _asassn(source: int, *, out: Path) -> dict[str, list[Point]]:
    cache = out / f"asassn_{source}.csv"
    if not cache.exists():
        r = httpx.get(ASASSN.format(source), params={"format": "csv", "exclude_quality": "0"}, timeout=180)
        r.raise_for_status()
        cache.write_text(r.text)
    rows = list(csv.DictReader(x for x in cache.read_text().splitlines() if not x.startswith("#")))
    bands: dict[str, list[Point]] = {}
    for x in rows:
        if x["band"] == "g" and float(x["flux_err"]) > 0:
            bands.setdefault(f"g {x['camera']}", []).append(
                (float(x["bjd"]) - JD_MJD, float(x["flux"]), float(x["flux_err"]))
            )
    return bands


def _atlas(ra: float, *, dec: float, end: float, out: Path) -> dict[str, list[Point]]:
    cache = out / f"atlas_{ra:.5f}_{dec:.5f}.txt"
    if not cache.exists():
        auth = {"Authorization": f"Token {os.environ['ATLAS_FORCEDPHOT_TOKEN']}", "Accept": "application/json"}
        with httpx.Client(headers=auth, timeout=120) as c:
            job = {"ra": ra, "dec": dec, "mjd_min": BASE[0], "mjd_max": end, "use_reduced": True, "send_email": False}
            while (r := c.post(ATLAS, data=job)).status_code == 429:
                time.sleep(60)
            r.raise_for_status()
            task = r.json()["url"]
            while not (s := c.get(task).json()).get("finishtimestamp"):
                time.sleep(15)
            if not s.get("result_url"):
                raise RuntimeError(f"ATLAS task ended without a result: {s.get('error_msg', '')}")
            cache.write_text(c.get(s["result_url"]).text)
            c.delete(task)
    lines = cache.read_text().splitlines()
    head = lines[0].lstrip("#").split()
    bands: dict[str, list[Point]] = {}
    for x in (dict(zip(head, ln.split(), strict=True)) for ln in lines[1:] if ln.strip()):
        if x["err"] == "0" and float(x["duJy"]) > 0:
            bands.setdefault(x["F"], []).append((float(x["MJD"]), float(x["uJy"]), float(x["duJy"])))
    return bands


def _marks(bands: dict[str, list[Point]], *, end: float) -> tuple[list[tuple], list[Point], bool]:
    marks, normal, any_level = [], [], False
    for band, pts in sorted(bands.items()):
        base = [f for t, f, _ in pts if BASE[0] <= t < BASE[1]]
        if len(base) < MIN_BASE:
            continue
        any_level = True
        level = st.median(base)
        scatter = 1.4826 * st.median(abs(f - level) for f in base)
        for t, f, e in sorted(p for p in pts if WATCH[0] <= p[0] <= end):
            under = (level - f) / math.hypot(e, scatter)
            kind = ("dim" if f <= DIM * level and under >= DIM_SIG else
                    "part" if f <= PART * level and under >= PART_SIG else
                    "normal" if f >= NORMAL * level else "")  # fmt: skip
            marks.append((t, band, kind, f / level, under))
            if kind == "normal":
                normal.append((t, f, e))
    return marks, normal, any_level


def _events(marks: list[tuple]) -> tuple[list[list[tuple]], list[list[tuple]]]:
    seq = sorted(m for m in marks if m[2])
    events, alerts = [], []
    for i, m in enumerate(seq):
        if m[2] != "dim" or any(m in e for e in events):
            continue
        run = [m]
        for n in seq[i + 1 :]:
            if n[0] - m[0] > SPAN_D or n[2] == "normal":
                break
            if n[2] == "dim":
                run.append(n)
        if len(run) >= 3 and len({math.floor(x[0]) for x in run}) >= 2:
            events.append(run)
    low = [m for m in seq if m[2] in ("dim", "part")]
    for i, m in enumerate(low):
        near = [n for n in low[i:] if n[0] - m[0] <= ALERT_D]
        if len({math.floor(x[0]) for x in near}) >= 2 and not any(m in a for a in alerts):
            alerts.append(near)
    return events, alerts


def _artefact(points: list[tuple], *, comps: list[list[tuple]]) -> bool:
    hit = [any(abs(c[0] - p[0]) <= MATCH_D for c in cm if c[2] in ("dim", "part") for p in points) for cm in comps]
    return sum(hit) >= 2


def _survey(name: str, *, target: dict, comps: list[dict], end: float, out: Path) -> str:
    marks, normal, ok = _marks(target, end=end)
    cm = [m for c in comps if (m := _marks(c, end=end))[2]]
    if not ok or len(cm) < 2:
        print(f"{name}: VOID, target level {'set' if ok else 'missing'}, {len(cm)} comparisons with a level")
        return "VOID"
    with (out / f"{name.lower().replace('-', '')}_normal.csv").open("w") as f:
        f.write("mjd,flux,flux_err\n" + "".join(f"{t:.5f},{x:.5g},{e:.3g}\n" for t, x, e in normal))
    print(f"{name}: {len(marks)} window points to MJD {end:.0f}, {len(normal)} normal, {len(cm)} comparisons")
    events, alerts = _events(marks)
    comp_marks = [c[0] for c in cm]
    call = "FAIL"
    for a in alerts:
        tag = "artefact" if _artefact(a, comps=comp_marks) else "ALERT"
        print(f"  ingress alert {tag}: " + ", ".join(f"{t:.2f} {b} {r:.2f}" for t, b, _, r, _ in a))
    for e in events:
        fake = _artefact(e, comps=comp_marks)
        ps = ", ".join(f"n={n}: {(e[0][0] - INGRESS) / n / 365.25:.2f} yr" for n in (1, 2, 3))
        print(f"  event MJD {e[0][0]:.2f}-{e[-1][0]:.2f}, {len(e)} dim points: {'ARTEFACT' if fake else 'EVENT'}; {ps}")
        if not fake:
            call = "PASS"
    if call == "FAIL" and end < WATCH[1]:
        call = "OPEN"
    print(f"{name}: {call}")
    return call


def main() -> None:
    """Fetch the window's photometry, print alerts, events and each survey's call, and write the normal points."""
    today = (datetime.now(tz=UTC) - datetime(1858, 11, 17, tzinfo=UTC)).days
    end = min(float(sys.argv[2]) if len(sys.argv) > 2 else float(today), WATCH[1])
    out = Path(sys.argv[1]) / f"watch-{date.today().isoformat()}"
    out.mkdir(parents=True, exist_ok=True)
    z = httpx.get(ZTF, params={"POS": f"CIRCLE {RA} {DEC} 0.0028", "FORMAT": "csv"}, timeout=180)
    z.raise_for_status()
    print(f"ZTF: {len(z.text.splitlines()) - 1} points within 10 arcsec (not part of the call)")
    comps = _comparisons()
    print(f"{len(comps)} comparisons: " + ", ".join(str(c[0]) for c in comps[:N_ASASSN]))
    calls = {
        "ASAS-SN": _survey("ASAS-SN", target=_asassn(SOURCE, out=out),
                           comps=[_asassn(c[0], out=out) for c in comps[:N_ASASSN]], end=end, out=out),
        "ATLAS": _survey("ATLAS", target=_atlas(RA, dec=DEC, end=end, out=out),
                         comps=[_atlas(c[1], dec=c[2], end=end, out=out) for c in comps[:N_ATLAS]], end=end, out=out),
    }  # fmt: skip
    v = set(calls.values())
    both = list(calls.values()).count("PASS")
    word = "PASS" if both else "VOID" if v == {"VOID"} else "FAIL" if v <= {"FAIL", "VOID"} else "OPEN"
    print(f"watch: {word}{', seen by both surveys' if both == 2 else ''}")


if __name__ == "__main__":
    main()
