"""Post-hoc checks the 2026-11-29 cold read of note.md asked for; none was preregistered. Each reuses the frozen rules.
concurrent: stricter definitions of abroad; frame: share by how a record was reachable and four years after the degree;
field: ORCID's field mix against Eurostat's and a field-and-band reweighting; fresh: share by record update date;
missed: records naming a Hungarian university only in text; audit: a seeded sample printed for hand-checking."""

import json
import random
import re
import sys
import urllib.parse
from collections import Counter
from pathlib import Path

import httpx

from doctorates_abroad.orcid_harvest import _get, _rows
from doctorates_abroad.recent_and_field_cuts import field
from doctorates_abroad.share_abroad import BANDS, NATIONAL, ROWS, degree_year, latest_country, wilson
from doctorates_abroad.training_split import boot, training, weighted

OUT = Path("out")
FRESH = OUT / "modified.json"
SEED, AUDIT_N, MISSED_N = 20261129, 60, 300
SHORT = re.compile(r"post-?doc|visiting|guest|vendég|intern\b|internship|exchange|marie|erasmus|fulbright", re.I)
# Eurostat ISCED-F 2013 broad fields per recent_and_field_cuts.py field class
EUROSTAT = {"medicine": ["F09"], "science-engineering": ["F05", "F06", "F07", "F08"],
            "social-humanities": ["F01", "F02", "F03", "F04"]}  # fmt: skip
UNIS = {  # the six largest doctoral universities, by ORCID name text, with the ids orcid_harvest.py searched
    "Semmelweis": "Semmelweis",
    "ELTE": "Eötvös Loránd",
    "Szeged": "University of Szeged OR Szegedi Tudományegyetem",
    "Debrecen": "University of Debrecen OR Debreceni Egyetem",
    "Pécs": "University of Pécs OR Pécsi Tudományegyetem",
    "BME": "Budapest University of Technology OR Budapesti Műszaki",
}


def _people() -> list[dict]:
    out = []
    for line in ROWS.read_text().splitlines():
        r = json.loads(line)
        year = degree_year(r["edu"])
        country = latest_country(r["emp"] or [])
        if year is None or not 2000 <= year <= 2024 or country is None:
            continue
        out.append({**r, "year": year, "abroad": country != "HU", "train": training(r["edu"], year=year)})
    return out


def _line(name: str, *, people: list[tuple[int, bool]]) -> str:
    k, n = sum(a for _, a in people), len(people)
    lo95, hi95 = boot(people)
    return f"{name}: {n} records, raw {k / n:.1%}, reweighted {weighted(people):.1%} ({lo95:.1%}–{hi95:.1%})"


def _latest(emp: list[dict]) -> dict:
    return max(emp, key=lambda e: (int(e["start"]) if str(e["start"]).isdigit() else 0, e["end"] == ""))


def concurrent() -> None:
    """Print the Hungarian-trained share abroad under two stricter definitions of abroad."""
    hu = [p for p in _people() if p["train"] == "HU"]
    print(_line("frozen definition", people=[(p["year"], p["abroad"]) for p in hu]))
    dual = [p for p in hu if p["abroad"] and any(e["country"] == "HU" and e["end"] == "" for e in p["emp"])]
    print(f"abroad but also holding a current Hungarian post: {len(dual)} of {sum(p['abroad'] for p in hu)}")
    print(_line("no current Hungarian post", people=[(p["year"], p["abroad"] and p not in dual) for p in hu]))
    short = [p for p in hu if p["abroad"] and SHORT.search(_latest(p["emp"])["role"])]
    rest = len([p for p in short if p not in dual])
    print(f"abroad in a postdoc, visiting, exchange or internship role: {len(short)}, {rest} without a current HU post")
    print(_line("neither", people=[(p["year"], p["abroad"] and p not in dual and p not in short) for p in hu]))
    ac = re.compile(
        r"univ|egyetem|institut|intézet|academy|akadémia|college|school|centre|center|kutató|research", re.I
    )
    for name, sel in (("academic employer", True), ("other employer", False)):
        g = [p for p in hu if bool(ac.search(_latest(p["emp"])["org"])) == sel]
        k = sum(p["abroad"] for p in g)
        print(f"{name}: {len(g)} records, {k / len(g):.1%} abroad")


def _registry(e: dict) -> bool:
    return e["country"] == "HU" and str(e["org_id"]).startswith(("https://ror", "grid"))


def frame() -> None:
    """Print the share abroad by how the record was reachable, and by band at a fixed four years after the degree."""
    print(f"records harvested: {len(json.loads((OUT / 'ids.json').read_text()))}")
    hu = [p for p in _people() if p["train"] == "HU"]
    for name, sel in (("education entry carries a Hungarian registry id", True), ("only other entries do", False)):
        print(_line(name, people=[(p["year"], p["abroad"]) for p in hu if any(map(_registry, p["edu"])) == sel]))
    for lo, hi in BANDS:
        held = []
        for p in hu:
            if not lo <= p["year"] <= hi or p["year"] + 4 > 2026:
                continue
            on = [e for e in p["emp"] if str(e["start"]).isdigit() and int(e["start"]) <= p["year"] + 4
                  and (e["end"] == "" or (str(e["end"]).isdigit() and int(e["end"]) >= p["year"] + 4))]  # fmt: skip
            if on:
                held.append(_latest(on)["country"] != "HU")
        print(f"{lo}–{hi}, post held four years after the degree: {len(held)}, {sum(held) / len(held):.1%} abroad")


def prior() -> None:
    """Print the countries of foreign-trained records' earlier study."""
    first = Counter()
    for p in _people():
        if p["train"] == "ABROAD":
            first.update({e["country"] for e in p["edu"] if e["country"] != "HU"})
    print(f"foreign-trained records by country of earlier study: {first.most_common(8)}")


def field_mix() -> None:
    """Print ORCID's field shares beside Eurostat's for 2013–2024 graduates, and a field-and-band reweighted share."""
    q = urllib.parse.urlencode({"geo": "HU", "isced11": "ED8", "sex": "T", "unit": "NR", "format": "JSON"})
    url = f"https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/educ_uoe_grad02?{q}"
    d = httpx.get(url, timeout=60).raise_for_status().json()
    fi, ti = d["dimension"]["iscedf13"]["category"]["index"], d["dimension"]["time"]["category"]["index"]
    nt = len(ti)
    nat = {k: sum(d["value"].get(str(fi[f] * nt + ti[str(y)]), 0) for f in fs for y in range(2013, 2025))
           for k, fs in EUROSTAT.items()}  # fmt: skip
    total = sum(nat.values())
    hu = [p for p in _people() if p["train"] == "HU"]
    for p in hu:
        p["field"] = field(p["edu"], year=p["year"])
    late = [p for p in hu if p["year"] >= 2013 and p["field"] in EUROSTAT]
    print(f"degree years 2013-2024, classified: {len(late)} ORCID records, {total} Eurostat graduates")
    for k in EUROSTAT:
        o = sum(p["field"] == k for p in late) / len(late)
        print(f"  {k}: ORCID {o:.1%}, Eurostat {nat[k] / total:.1%}, ratio {o / (nat[k] / total):.2f}")
    cls = [p for p in hu if p["field"] in EUROSTAT]
    nat_band = {b: sum(v for y, v in NATIONAL.items() if b[0] <= y <= b[1]) for b in BANDS}
    est = 0.0
    for b in BANDS:
        for k in EUROSTAT:
            cell = [p["abroad"] for p in cls if b[0] <= p["year"] <= b[1] and p["field"] == k]
            est += (sum(cell) / len(cell)) * nat_band[b] / sum(nat_band.values()) * nat[k] / total
    print(f"classified Hungarian-trained, band-reweighted {weighted([(p['year'], p['abroad']) for p in cls]):.1%}; "
          f"band-and-field reweighted {est:.1%} (field shares from 2013-2024 applied to every band)")  # fmt: skip


def fresh() -> None:
    """Fetch each in-scope record's last-modified date once, then print the share by update year."""
    people = _people()
    got = json.loads(FRESH.read_text()) if FRESH.exists() else {}
    for n, p in enumerate([p for p in people if p["orcid"] not in got], start=1):
        hist = _get(url=f"https://pub.orcid.org/v3.0/{p['orcid']}/record").get("history") or {}
        got[p["orcid"]] = ((hist.get("last-modified-date") or {}).get("value") or 0) // 1000
        if n % 200 == 0:
            FRESH.write_text(json.dumps(got))
            print(f"fetched {n}", flush=True)
    FRESH.write_text(json.dumps(got))
    hu = [p for p in people if p["train"] == "HU"]
    year = {k: 1970 + v // 31_557_600 for k, v in got.items()}
    for name, sel in (("updated 2025-2026", lambda y: y >= 2025), ("updated 2023-2024", lambda y: 2023 <= y <= 2024),
                      ("last updated before 2023", lambda y: y < 2023)):  # fmt: skip
        g = [(p["year"], p["abroad"]) for p in hu if sel(year[p["orcid"]])]
        k = sum(a for _, a in g)
        a, b = wilson(k, n=len(g))
        print(f"{name}: {len(g)} records, raw {k / len(g):.1%} ({a:.1%}–{b:.1%})")
    print(
        _line(
            "updated 2025-2026, reweighted", people=[(p["year"], p["abroad"]) for p in hu if year[p["orcid"]] >= 2025]
        )
    )


def missed() -> None:
    """Count records naming a big university only in free text, then code a sample by the frozen rules."""
    ids = json.loads((OUT / "ids.json").read_text())
    pool: list[str] = []
    for name, text in UNIS.items():
        terms = " OR ".join(f'affiliation-org-name:"{t.strip()}"' for t in text.split(" OR "))
        start, hits = 0, []
        while True:
            q = urllib.parse.urlencode({"q": f"({terms})", "rows": 1000, "start": start})
            d = _get(url=f"https://pub.orcid.org/v3.0/expanded-search/?{q}")
            hits += [r["orcid-id"] for r in d.get("expanded-result") or []]
            start += 1000
            if start >= d["num-found"] or start >= 10_000:
                break
        new = [h for h in hits if h not in ids]
        print(f"{name}: {d['num-found']} name it in text; {len(new)} of the {len(hits)} read are not in the harvest")
        pool += new
    pool = sorted(set(pool))
    rng = random.Random(SEED)
    sample = rng.sample(pool, min(MISSED_N, len(pool)))
    doc = emp_n = 0
    coded: list[tuple[bool, str]] = []
    for o in sample:
        edu = _rows(group=_get(url=f"https://pub.orcid.org/v3.0/{o}/educations"), kind="education")
        y = degree_year(edu)
        if y is not None and 2000 <= y <= 2024:
            doc += 1
            emp = _rows(group=_get(url=f"https://pub.orcid.org/v3.0/{o}/employments"), kind="employment")
            country = latest_country(emp)
            emp_n += country is not None
            if country is not None:
                coded.append((country != "HU", training(edu, year=y)))
    print(f"{len(pool)} missed records in total; of {len(sample)} sampled, {doc} hold a dated 2000-2024 Hungarian "
          f"doctorate and {emp_n} of those an employer")  # fmt: skip
    for name in ("HU", "ABROAD", "NONE"):
        g = [a for a, t in coded if t == name]
        print(f"  training {name}: {len(g)} records, {sum(g)} abroad")


def audit() -> None:
    """Print a seeded sample of in-scope records, compactly, with the rules' codes, for a hand check."""
    people = _people()
    for p in random.Random(SEED).sample(people, AUDIT_N):
        print(f"== {p['orcid']} coded: degree {p['year']}, abroad {p['abroad']}, training {p['train']}, "
              f"field {field(p['edu'], year=p['year'])}")  # fmt: skip
        for e in p["edu"]:
            print(
                f"  edu {e['start']}-{e['end']} {e['country']} | {e['role'][:50]} | {e['dept'][:50]} | {e['org'][:40]}"
            )
        for e in p["emp"]:
            print(f"  emp {e['start']}-{e['end']} {e['country']} | {e['role'][:40]} | {e['org'][:50]}")


if __name__ == "__main__":
    checks = {"concurrent": concurrent, "frame": frame, "prior": prior, "field": field_mix, "fresh": fresh}
    {**checks, "missed": missed, "audit": audit}[sys.argv[1]]()
