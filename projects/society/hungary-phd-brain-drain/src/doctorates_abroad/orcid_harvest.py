"""Harvest ORCID records tied to Hungarian universities through the anonymous public API, resumably.
`ids` lists every ROR education organisation in Hungary, searches ORCID by its ROR and GRID ids and writes the union;
`fetch` pulls each record's /educations, and /employments only when one is Hungarian (emp null otherwise), into JSONL.
Arguments: ids | fetch   (from the probe folder; writes into results/)"""

import gzip
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path("out")
IDS, ROWS = OUT / "ids.json", OUT / "activities.jsonl"
HEAD = {
    "Accept": "application/json",
    "Accept-Encoding": "gzip",
    "User-Agent": "centaur-renaissance-research/0.1 (research probe)",
}
WORKERS = 3
QUOTA_WAIT_S, QUOTA_TRIES = 900, 104  # anonymous reads are capped at 25,000 a day per IP; HTTP 429 until it resets
PAGE = 1000  # expanded-search's largest page


def _get(url: str) -> dict:
    for wait in (2, 8, 30, 120, 300, 600, *[QUOTA_WAIT_S] * QUOTA_TRIES):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEAD), timeout=60) as r:
                raw = r.read()
                return json.loads(gzip.decompress(raw) if r.headers.get("Content-Encoding") == "gzip" else raw)
        except urllib.error.HTTPError as err:
            if err.code in (404, 409, 410):  # deactivated, locked or deprecated record: nothing public to read
                return {}
            print(f"⚠️ {url[:80]}: {err}; retry in {wait}s", flush=True)
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError) as err:
            print(f"⚠️ {url[:80]}: {err}; retry in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"gave up on {url}")


def ids() -> None:
    """Write every ORCID id whose record names a Hungarian education organisation by ROR or GRID id."""
    orgs, page = [], 1
    while True:
        q = urllib.parse.urlencode({"filter": "country.country_code:HU,types:education", "page": page})
        d = _get(url=f"https://api.ror.org/v2/organizations?{q}")
        orgs += d["items"]
        if page * 20 >= d["number_of_results"]:
            break
        page += 1
    found: dict[str, list[str]] = {}
    for o in orgs:
        keys = [f'ror-org-id:"{o["id"]}"'] + [
            f'grid-org-id:"{g}"' for x in o["external_ids"] if x["type"] == "grid" for g in x["all"]
        ]
        for key in keys:
            start = 0
            while True:
                q = urllib.parse.urlencode({"q": key, "rows": PAGE, "start": start})
                d = _get(url=f"https://pub.orcid.org/v3.0/expanded-search/?{q}")
                for r in d.get("expanded-result") or []:
                    found.setdefault(r["orcid-id"], []).append(o["id"])
                start += PAGE
                if start >= d["num-found"]:
                    break
    IDS.write_text(json.dumps(found))
    print(f"✅ {len(found)} records from {len(orgs)} organisations", flush=True)


def _rows(group: dict, *, kind: str) -> list[dict]:
    out = []
    for g in group.get("affiliation-group", []):
        for s in g["summaries"]:
            x = s[f"{kind}-summary"]
            org = x["organization"]
            dis = org.get("disambiguated-organization") or {}
            out.append(
                {
                    "role": x.get("role-title") or "",
                    "dept": x.get("department-name") or "",
                    "org": org["name"],
                    "country": org["address"]["country"],
                    "org_id": dis.get("disambiguated-organization-identifier", ""),
                    "start": ((x.get("start-date") or {}).get("year") or {}).get("value", ""),
                    "end": ((x.get("end-date") or {}).get("year") or {}).get("value", ""),
                }
            )
    return out


def _one(orcid: str) -> str:
    base = f"https://pub.orcid.org/v3.0/{orcid}"
    rows: dict = {"orcid": orcid, "edu": _rows(group=_get(url=f"{base}/educations"), kind="education")}
    hungarian = any(e["country"] == "HU" for e in rows["edu"])
    rows["emp"] = _rows(group=_get(url=f"{base}/employments"), kind="employment") if hungarian else None
    return json.dumps(rows)


def fetch() -> None:
    """Fetch the educations and employments of every listed record not yet in the JSONL."""
    todo = sorted(set(json.loads(IDS.read_text())))
    done = {json.loads(line)["orcid"] for line in ROWS.read_text().splitlines()} if ROWS.exists() else set()
    todo = [i for i in todo if i not in done]
    print(f"⏳ {len(todo)} to fetch, {len(done)} done", flush=True)
    with ROWS.open("a") as f, ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for n, line in enumerate(pool.map(_one, todo), start=1):
            f.write(line + "\n")
            if n % 500 == 0:
                f.flush()
                print(f"fetched {n}/{len(todo)}", flush=True)
    print("✅ fetch done", flush=True)


if __name__ == "__main__":
    {"ids": ids, "fetch": fetch}[sys.argv[1]]()
