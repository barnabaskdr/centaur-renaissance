"""Extend the six-university text search to every Hungarian education organisation ROR lists, then estimate the share
abroad with each of the six universities as its own stratum and the rest as one, weighted by FIR degree shares.
`pool` searches ORCID by every ROR name, `fetch` pulls new records like orcid_harvest.py, `score` applies the frozen
rule. Arguments: pool | fetch | score   (from the probe folder; writes into results/)"""

import json
import random
import re
import sys
import unicodedata
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from doctorates_abroad.degree_shares import UNIVERSITIES, _complete, by_year
from doctorates_abroad.missed_records import HEADLINE_CI, MISSED
from doctorates_abroad.missed_records import POOL as SIX_POOL
from doctorates_abroad.orcid_harvest import PAGE, _get, _one
from doctorates_abroad.share_abroad import BANDS, DOCTORATE, NOT_YET, ROWS, latest_country
from doctorates_abroad.training_split import RESAMPLES, SEED, training, weighted

OUT = Path("out")
NAMES, POOL, NEW = OUT / "national_names.json", OUT / "national_ids.json", OUT / "national_activities.jsonl"
WORKERS = 3
MIN_NAME = 8  # characters; shorter ROR names are acronyms or city names that match unrelated organisations
MIN_UNI = 60  # a six-university stratum below this, or with an empty band, merges into the rest stratum
MIN_REST = 150  # void below this many rest-stratum records, as the strata test's floor
UNI_TEXT = {  # FIR name -> the doctoral organisation text it claims, as university_strata.py's SIX pattern split up
    UNIVERSITIES[0]: r"semmelweis",
    UNIVERSITIES[1]: r"e[öo]tv[öo]s lor[áa]nd|\belte\b",
    UNIVERSITIES[2]: r"szeged",
    UNIVERSITIES[3]: r"debrecen",
    UNIVERSITIES[4]: r"p[ée]cs",
    UNIVERSITIES[5]: r"budapest university of technology|budapesti m[űu]szaki|\bbme\b",
}
SIX = re.compile("|".join(UNI_TEXT.values()), re.I)

Person = tuple[int, bool]


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower().strip()


def pool() -> None:
    """Write every record naming a non-six Hungarian education organisation in text that no earlier pool holds."""
    orgs, page = [], 1
    while True:
        q = urllib.parse.urlencode({"filter": "country.country_code:HU,types:education", "page": page})
        d = _get(url=f"https://api.ror.org/v2/organizations?{q}")
        orgs += d["items"]
        if page * 20 >= d["number_of_results"]:
            break
        page += 1
    names = sorted({
        n["value"] for o in orgs for n in o["names"]
        if "acronym" not in n["types"] and len(n["value"]) >= MIN_NAME and not SIX.search(n["value"])
    })  # fmt: skip
    NAMES.write_text(json.dumps({"organisations": len(orgs), "names": names}, ensure_ascii=False))
    seen = set(json.loads((OUT / "ids.json").read_text())) | set(json.loads(SIX_POOL.read_text()))
    found: set[str] = set()
    for name in names:
        start = 0
        while True:
            q = urllib.parse.urlencode({"q": f'affiliation-org-name:"{name}"', "rows": PAGE, "start": start})
            d = _get(url=f"https://pub.orcid.org/v3.0/expanded-search/?{q}")
            found |= {r["orcid-id"] for r in d.get("expanded-result") or []}
            start += PAGE
            if start >= d["num-found"]:
                break
        print(f"step: {name}: {d['num-found']} name it", flush=True)
    new = sorted(found - seen)
    POOL.write_text(json.dumps(new))
    print(f"✅ {len(orgs)} organisations, {len(names)} names, {len(new)} new records", flush=True)


def fetch() -> None:
    """Fetch every pooled record not yet in the national JSONL."""
    done = {json.loads(line)["orcid"] for line in NEW.read_text().splitlines()} if NEW.exists() else set()
    todo = [i for i in json.loads(POOL.read_text()) if i not in done]
    print(f"⏳ {len(todo)} to fetch, {len(done)} done", flush=True)
    with NEW.open("a") as f, ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for n, line in enumerate(ex.map(_one, todo), start=1):
            f.write(line + "\n")
            if n % 250 == 0:
                f.flush()
                print(f"step: fetched {n} / {len(todo)}", flush=True)
    print("✅ fetch done", flush=True)


def _doctorate(edu: list[dict]) -> tuple[int, str] | None:
    docs = [
        (int(e["end"]), e["org"] or "")
        for e in edu
        if e["country"] == "HU" and DOCTORATE.search(e["role"]) and not NOT_YET.search(e["role"])
        and str(e["end"]).isdigit() and 1950 <= int(e["end"]) <= 2025
    ]  # fmt: skip
    if not docs:
        return None
    year = min(y for y, _ in docs)
    orgs = [o for y, o in docs if y == year]
    six = [u for o in orgs for u, pat in UNI_TEXT.items() if re.search(pat, o, re.I)]
    return year, six[0] if six else _fold(orgs[0])


# Hungarian-trained 2000-2024 doctorates with an employer, keyed by FIR university or folded organisation text.
def _people(paths: list[Path]) -> dict[str, list[Person]]:
    out: dict[str, list[Person]] = {}
    seen: set[str] = set()
    for path in paths:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            doc = _doctorate(r["edu"])
            country = latest_country(r["emp"] or [])
            if r["orcid"] in seen or doc is None or country is None or not 2000 <= doc[0] <= 2024:
                continue
            if training(r["edu"], year=doc[0]) == "HU":
                seen.add(r["orcid"])
                out.setdefault(doc[1], []).append((doc[0], country != "HU"))
    return out


def _weights() -> dict[str, float]:
    years = _complete(by_year())
    total = sum(t for _, t in years.values())
    return {u: sum(s[u] for s, _ in years.values()) / total for u in UNIVERSITIES}


def _full(people: list[Person]) -> bool:
    return all(any(lo <= y <= hi for y, _ in people) for lo, hi in BANDS)


def _estimate(*, strata: dict[str, list[Person]], w: dict[str, float]) -> float:
    return sum(w[k] * weighted(p) for k, p in strata.items())


# One draw: persons within each university's degree bands; whole organisations, with replacement, in the rest.
def _draw(*, rng: random.Random, strata: dict[str, list[Person]], rest: list[list[Person]]) -> dict[str, list[Person]]:
    out = {}
    for k, p in strata.items():
        if k == "rest":
            while not _full(drawn := [x for c in (rng.choice(rest) for _ in rest) for x in c]):
                pass
            out[k] = drawn
        else:
            bands = [[x for x in p if lo <= x[0] <= hi] for lo, hi in BANDS]
            out[k] = [rng.choice(b) for b in bands for _ in b]
    return out


def score() -> None:
    """Print each stratum, the degree-weighted estimate with its clustered interval and the frozen reading."""
    w = _weights()
    w["rest"] = 1 - sum(w.values())
    found = _people([ROWS, MISSED, NEW])
    harvest_only = _people([ROWS, MISSED])
    added = sum(map(len, found.values())) - sum(map(len, harvest_only.values()))
    print(f"new national records adding a Hungarian-trained doctorate: {added}")
    strata = {u: found.pop(u, []) for u in UNIVERSITIES}
    for u, p in list(strata.items()):
        bands = [sum(1 for y, _ in p if lo <= y <= hi) for lo, hi in BANDS]
        print(f"{u}: weight {w[u]:.3f}, {len(p)} with an employer, bands {bands}", end="")
        if len(p) < MIN_UNI or not _full(p):
            print(" -> merged into the rest")
            w["rest"] += w.pop(u)
            found[_fold(u)] = strata.pop(u)
        else:
            print(f", reweighted {weighted(p):.1%}")
    rest = [p for p in found.values() if p]
    strata["rest"] = [x for c in rest for x in c]
    bands = [sum(1 for y, _ in strata["rest"] if lo <= y <= hi) for lo, hi in BANDS]
    print(f"rest: weight {w['rest']:.3f}, {len(strata['rest'])} in {len(rest)} organisation texts, bands {bands}")
    if len(strata["rest"]) < MIN_REST or not _full(strata["rest"]):
        print("VOID: the rest stratum is under the minimum or has an empty band")
        return
    print(f"rest reweighted {weighted(strata['rest']):.1%}")
    est = _estimate(strata=strata, w=w)
    rng = random.Random(SEED)
    draws = sorted(_estimate(strata=_draw(rng=rng, strata=strata, rest=rest), w=w) for _ in range(RESAMPLES))
    lo, hi = draws[int(0.025 * RESAMPLES)], draws[int(0.975 * RESAMPLES) - 1]
    print(f"degree-weighted estimate: {est:.1%} ({lo:.1%}–{hi:.1%})")
    holds = HEADLINE_CI[0] <= est <= HEADLINE_CI[1]
    print(f"estimate within the headline interval: {'HOLDS' if holds else 'REVISED'}")


if __name__ == "__main__":
    {"pool": pool, "fetch": fetch, "score": score}[sys.argv[1]]()
