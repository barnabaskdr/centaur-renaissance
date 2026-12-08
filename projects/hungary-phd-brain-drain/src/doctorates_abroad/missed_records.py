"""Bound the share abroad among records the ROR/GRID harvest missed: those naming one of the six largest doctoral
universities only by free-text organisation name (a Ringgold-keyed entry carries the name too, so it is caught).
`pool` rebuilds referee_checks.py's name search; `fetch` pulls each record like orcid_harvest.py; `score` applies the
frozen rules. Arguments: pool | fetch | score   (from the probe folder; writes into results/)"""

import json
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from doctorates_abroad.orcid_harvest import _get, _one
from doctorates_abroad.referee_checks import UNIS
from doctorates_abroad.share_abroad import BANDS, ROWS, degree_year, latest_country
from doctorates_abroad.training_split import boot, training, weighted

OUT = Path("out")
POOL, MISSED = OUT / "missed_ids.json", OUT / "missed_activities.jsonl"
WORKERS = 3
HEADLINE_CI = (0.171, 0.217)  # probe.md's frozen Hungarian-trained headline interval
MIN_MISSED = 150  # void below this many Hungarian-trained missed records with an employer


def pool() -> None:
    """Write every record naming one of the six universities in text that the harvest's id list lacks."""
    ids = set(json.loads((OUT / "ids.json").read_text()))
    found: set[str] = set()
    for name, text in UNIS.items():
        terms = " OR ".join(f'affiliation-org-name:"{t.strip()}"' for t in text.split(" OR "))
        start = 0
        while True:
            q = urllib.parse.urlencode({"q": f"({terms})", "rows": 1000, "start": start})
            d = _get(url=f"https://pub.orcid.org/v3.0/expanded-search/?{q}")
            found |= {r["orcid-id"] for r in d.get("expanded-result") or []}
            start += 1000
            if start >= d["num-found"]:
                break
        print(f"{name}: {d['num-found']} name it in text", flush=True)
    new = sorted(found - ids)
    POOL.write_text(json.dumps(new))
    print(f"✅ {len(new)} missed records", flush=True)


def fetch() -> None:
    """Fetch every pooled record not yet in the missed JSONL."""
    done = {json.loads(line)["orcid"] for line in MISSED.read_text().splitlines()} if MISSED.exists() else set()
    todo = [i for i in json.loads(POOL.read_text()) if i not in done]
    print(f"⏳ {len(todo)} to fetch, {len(done)} done", flush=True)
    with MISSED.open("a") as f, ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for n, line in enumerate(ex.map(_one, todo), start=1):
            f.write(line + "\n")
            if n % 250 == 0:
                f.flush()
                print(f"fetched {n} / {len(todo)}", flush=True)
    print("✅ fetch done", flush=True)


def _hu_trained(path: Path) -> list[tuple[int, bool]]:
    out = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        year = degree_year(r["edu"])
        country = latest_country(r["emp"] or [])
        if year is None or not 2000 <= year <= 2024 or country is None:
            continue
        if training(r["edu"], year=year) == "HU":
            out.append((year, country != "HU"))
    return out


def _report(name: str, *, people: list[tuple[int, bool]]) -> tuple[float, float, float]:
    share, (lo, hi) = weighted(people), boot(people)
    k = sum(a for _, a in people)
    print(
        f"{name}: {len(people)} with an employer, raw {k / len(people):.1%}, reweighted {share:.1%} ({lo:.1%}–{hi:.1%})"
    )
    return share, lo, hi


def score() -> None:
    """Print the missed and combined Hungarian-trained shares and the frozen readings."""
    harvest, missed = _hu_trained(ROWS), _hu_trained(MISSED)
    for lo, hi in BANDS:
        print(f"  missed {lo}–{hi}: {sum(1 for y, _ in missed if lo <= y <= hi)} records")
    if len(missed) < MIN_MISSED or not all(any(lo <= y <= hi for y, _ in missed) for lo, hi in BANDS):
        print(f"VOID: {len(missed)} missed Hungarian-trained records, or a band is empty")
        return
    _report("harvest", people=harvest)
    _, m_lo, m_hi = _report("missed", people=missed)
    c, _, _ = _report("combined", people=harvest + missed)
    holds = HEADLINE_CI[0] <= c <= HEADLINE_CI[1]
    print(f"combined within the headline interval: {'HOLDS' if holds else 'REVISED'}")
    differs = not m_lo <= weighted(harvest) <= m_hi
    print(f"missed group's interval excludes the harvest share: {'DIFFERS' if differs else 'SAME'}")


if __name__ == "__main__":
    {"pool": pool, "fetch": fetch, "score": score}[sys.argv[1]]()
