"""Post-hoc cold-read checks, none preregistered. null: how close random bearings at the same stations put a passing
end point to each check position (Kisvarsány geocoded through Nominatim); table: journal-only and storm-flagged events
per decade and out/catalogue_s1.tsv; bearings: whether each coded vanishing bearing points at its path's end point;
drop: each path without its one contested report. Usage: cold_read_checks.py null|table|bearings|drop."""

import csv
import itertools
import math
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

from press_fireballs.triangulate_paths import (
    HALF,
    MAX_KM2,
    MIN_SPREAD,
    POINTS,
    REACH_KM,
    SOUND_KM,
    _event,
    _geocode,
    _xy,
)

OUT = Path("out")
SEED, DRAWS, CELL = 20261129, 2000, 5.0
TABLES = {
    "1870s": "fireball_events_1870s.tsv",
    "1880s": "fireball_events_1880s.tsv",
    "1890s": "fireball_events_1890s.tsv",
    "1900s": "fireball_events_1900s.tsv",
    "1910s": "fireball_events_1910s.tsv",
    "1920s": "fireball_events_1920s.tsv",
    "1930s": "fireball_events_1930s_full.tsv",
}
JOURNALS = {
    "termeszettudomanyi kozlony",
    "az idojaras",
}  # compared unaccented: the 1890s table spells TK without accents
SUCC = re.compile(r"\(?successor\)?\s*$")  # the 1900s tables tag each report's own territory last in the note
DATED = re.compile(r"^\d{4}-\d{2}(?!/)(?!.* or \d{2}-)")  # a span over two months is not dated to the month
CITED = re.compile(r"Az Id[őo]j[áa]r[áa]s|Természettudományi Közlöny", re.I)  # a journal a row's note cites
# Arcanum hits for "azonban" per decade (docs/fireball_rule_tauti_coverage.md), the corpus-size control
AZONBAN = {"1870s": 327778, "1880s": 497685, "1890s": 875930, "1900s": 1359820, "1910s": 1290287, "1920s": 1727941,
           "1930s": 2383235}  # fmt: skip
STORM = re.compile(r"(?<!no )(?<!without )(storm|thunder|lightning|downpour|rainstorm)", re.I)
# Nyírábrány from the Meteoritical Bulletin (47°33'N 22°01.5'E); Orosháza is where Az Időjárás put the 1935 burst
# 1905 has no independent position, so only its pass rate is printed
CHECKS = {"1905-06-11": None, "1914-05-24": "Kisvarsány", "1935-04-01": "Orosháza", "1914-07-17": "Nyírábrány"}
ROSE = [i * 45.0 for i in range(8)]  # the frozen rule codes eight points, so random bearings are drawn from them
NYIRABRANY = (47.55, 22.025)
# Sânnicolau Mare's day is disputed between its papers; Kassa's is the only travel code making 1914's path agree
DROPS = {"1935-04-01": "Sânnicolau Mare", "1914-05-24": "Kassa"}
CENTRES = {"1905-06-11": (46.12, 18.99), "1914-05-24": (48.16, 22.09), "1935-04-01": (46.89, 20.09)}  # Table 2


def _plain(paper: str) -> str:
    return unicodedata.normalize("NFKD", paper.strip()).encode("ascii", "ignore").decode().lower()


def _grid() -> np.ndarray:
    span = np.arange(-REACH_KM, REACH_KM + CELL, CELL)
    gx, gy = np.meshgrid(span, span)
    return np.column_stack([gx.ravel(), gy.ravel()])


def _best(sts: list[tuple[float, float]], *, bearings: list[float], sound: list, grid: np.ndarray) -> tuple | None:
    best, rank = None, None
    inside = []
    for (sx, sy), b in zip(sts, bearings, strict=True):
        dx, dy = grid[:, 0] - sx, grid[:, 1] - sy
        az = np.degrees(np.arctan2(dx, dy)) % 360
        dist = np.hypot(dx, dy)
        inside.append(((np.abs((az - b + 180) % 360 - 180) <= HALF) & (dist <= REACH_KM), dist > REACH_KM - 2 * CELL))
    for k in range(len(sts), 1, -1):
        for sub in itertools.combinations(range(len(sts)), k):
            bs = [bearings[i] for i in sub]
            if max(abs((a - b + 180) % 360 - 180) for a, b in itertools.combinations(bs, 2)) < MIN_SPREAD:
                continue
            m = np.logical_and.reduce([inside[i][0] for i in sub])
            if not m.any():
                continue
            edge = bool(np.logical_or.reduce([inside[i][1] & m for i in sub]).any())
            area = m.sum() * CELL**2
            c = grid[m].mean(axis=0)
            far = sum(math.dist(s, c) > SOUND_KM for s in sound)
            r = (not edge and area < MAX_KM2 and not far, not edge, k, -area)
            if rank is None or r > rank:
                best, rank = (c, r[0]), r
    return best


def null(drop: dict[str, str] | None = None) -> None:
    """Print, per check, the observed distance and the share of rule-passing random-bearing draws as close or closer."""
    with open(OUT / "fireball_stations.tsv") as fh:
        where = {r["station"]: (float(r["lat"]), float(r["lon"])) for r in csv.DictReader(
            fh, delimiter="\t") if r["lat"]}  # fmt: skip
    lat, lon = _geocode("Kisvarsány")
    refs = {"Kisvarsány": (float(lat), float(lon)), "Orosháza": where["Orosháza"], "Nyírábrány": NYIRABRANY}
    print(f"Kisvarsány geocoded at {float(lat):.4f}N {float(lon):.4f}E")
    with open(OUT / "fireball_triangulation_codes.tsv") as fh:
        codes = list(csv.DictReader(fh, delimiter="\t"))
    grid, rng = _grid(), np.random.default_rng(SEED)
    for event, name in CHECKS.items():
        if drop is not None and event not in drop:
            continue
        codes = [r for r in codes if drop is None or r["station"] != drop[event] or r["event"] != event]
        rows = [r for r in codes if r["event"] == event and r["vanish"] and r["station"] in where]
        origin = where[rows[0]["station"]]
        sts = [_xy(origin, p=where[r["station"]]) for r in rows]
        sound = [_xy(origin, p=where[r["station"]]) for r in codes
                 if r["event"] == event and r["detonation"] == "yes" and r["station"] in where]  # fmt: skip
        got = _best(sts, bearings=[POINTS[r["vanish"]] for r in rows], sound=sound, grid=grid)
        if got is None:
            sys.exit(f"{event}: no overlap for the coded bearings")
        c, ok = got
        ends = []
        for _ in range(DRAWS):
            got = _best(sts, bearings=list(rng.choice(ROSE, len(sts))), sound=sound, grid=grid)
            if got and got[1]:
                ends.append(got[0])
        if name is None:
            print(f"{event}: {len(ends)} of {DRAWS} random draws pass the area rule")
            continue
        ref = _xy(origin, p=refs[name])
        obs = math.dist(c, ref)
        d = np.array([math.dist(e, ref) for e in ends])
        print(f"{event} to {name}: observed {obs:.0f} km (rule passed {ok}); {len(d)} of {DRAWS} random draws pass "
              f"the area rule; share within the observed distance {np.mean(d <= obs):.3f} "
              f"(x{len(CHECKS) - 1} comparisons {min(1, np.mean(d <= obs) * (len(CHECKS) - 1)):.2f}); "
              f"median {np.median(d):.0f} km")  # fmt: skip


def drop() -> None:
    """Print each path event rescored without its contested report, then the null check for 1935 without it."""
    with open(OUT / "fireball_stations.tsv") as fh:
        where = {r["station"]: (float(r["lat"]), float(r["lon"])) for r in csv.DictReader(
            fh, delimiter="\t") if r["lat"]}  # fmt: skip
    with open(OUT / "fireball_triangulation_codes.tsv") as fh:
        codes = list(csv.DictReader(fh, delimiter="\t"))
    for event, station in DROPS.items():
        rows = [r for r in codes if r["event"] == event and r["station"] != station]
        print(f"{event} without {station}: {_event(rows, where=where)}")
    null(drop={"1935-04-01": DROPS["1935-04-01"]})


def _first(rows: list[dict], *, e: dict) -> str:
    got = min(r["paper_date"] for r in rows if r["event"] == e["event"])
    return got[:7] if got < e["date"][:10] else got


def bearings() -> None:
    """Print, for each path event, whether each coded vanishing bearing points at its end-point centre (Table 2)."""
    with open(OUT / "fireball_stations.tsv") as fh:
        where = {r["station"]: (float(r["lat"]), float(r["lon"])) for r in csv.DictReader(
            fh, delimiter="\t") if r["lat"]}  # fmt: skip
    with open(OUT / "fireball_triangulation_codes.tsv") as fh:
        codes = list(csv.DictReader(fh, delimiter="\t"))
    for event, centre in CENTRES.items():
        rows = [r for r in codes if r["event"] == event and r["vanish"] and r["station"] in where]
        hits = 0
        for r in rows:
            x, y = _xy(where[r["station"]], p=centre)
            az = math.degrees(math.atan2(x, y)) % 360
            ok = abs((az - POINTS[r["vanish"]] + 180) % 360 - 180) <= HALF
            hits += ok
            print(f"  {event} {r['station']}: coded {r['vanish']}, end point at {az:.0f} deg, {'in' if ok else 'OUT'}")
        print(f"{event}: {hits} of {len(rows)} vanishing bearings contain the end point")


# 0 for a domestic report, 1 for a domestic event's report tagged as seen from a successor state, 2 otherwise.
def _rank(r: dict[str, str]) -> int:
    return 0 if r["territory"] == "hungary" and not SUCC.search(r["note"]) else 1 if r["territory"] == "hungary" else 2


def table() -> None:
    """Print per decade the primary, journal-only and storm-flagged counts and write the supplementary table."""
    keep, per_day = [], 0
    for decade, name in TABLES.items():
        with open(OUT / name, newline="") as fh2:
            rows = list(csv.DictReader(fh2, delimiter="\t"))
        events: dict[str, dict] = {}
        for r in rows:  # an event's domestic row speaks for it, so a successor-state row cannot hide its own event
            if r["event"] not in events or _rank(r) < _rank(events[r["event"]]):
                events[r["event"]] = r
        first = {
            e: min(r["date"] for r in rows if r["event"] == e and DATED.match(r["date"]))
            for e in events
            if DATED.match(events[e]["date"])
        }
        papers: dict[str, set[str]] = {}
        names: dict[str, set[str]] = {}
        for r in rows:
            cited = [p.strip() for p in r["paper"].split(";")] + CITED.findall(r["note"])
            papers.setdefault(r["event"], set()).update(_plain(p) for p in cited)
            names.setdefault(r["event"], set()).update(cited)
        prim = [
            e for e in events.values() if e["territory"] == "hungary" and e["ball"] == "no" and DATED.match(e["date"])
        ]
        jonly = [e for e in prim if papers[e["event"]] <= JOURNALS]
        storm = [e for e in events.values() if e["territory"] == "hungary" and e["ball"] == "yes"
                 and STORM.search(e["note"])]  # fmt: skip
        balls = [e for e in events.values() if e["territory"] == "hungary" and e["ball"] == "yes"]
        undated = [e for e in events.values() if e["territory"] == "hungary" and e["ball"] == "no"
                   and not DATED.match(e["date"])]  # fmt: skip
        print(f"{decade}: domestic ball-flagged {len(balls)}, domestic not dated to a month {len(undated)}")
        days = {e["date"][:10] for e in prim if len(e["date"]) >= 10}
        per_day += len(days) + sum(len(e["date"]) < 10 for e in prim)
        print(
            f"{decade}: primary {len(prim)}, journal only {len(jonly)}, domestic storm-flagged {len(storm)}, "
            f"per 100k azonban {len(prim) / AZONBAN[decade] * 1e5:.2f}; one event per day "
            f"{len(days) + sum(len(e['date']) < 10 for e in prim)}"
        )
        for e in storm:
            print(f"  storm-flagged {e['event']}: {e['note'][:160]}")
        keep += [{"decade": decade, "event": e["event"], "date": first[e["event"]], "place": e["place"],
                  "sources": "; ".join(sorted(names[e["event"]])), "first_report": _first(rows, e=e),
                  "journal_only": "yes" if e in jonly else "no"} for e in prim]  # fmt: skip
    with (OUT / "catalogue_s1.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(keep[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(keep)
    print(f"all decades: primary {len(keep)}, one event per day {per_day}")
    print(f"wrote {len(keep)} rows to out/catalogue_s1.tsv")


if __name__ == "__main__":
    {"null": null, "table": table, "bearings": bearings, "drop": drop}[sys.argv[1]]()
