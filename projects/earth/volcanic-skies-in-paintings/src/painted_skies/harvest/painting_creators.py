"""Write data/creators.csv (q, creator): each harvested landscape's Wikidata creators (P170), one row per pair.
Arguments: none   (from the probe folder; reads both data/landscapes-*.csv)"""

import csv
import json
import subprocess
import time
import urllib.parse
from pathlib import Path

UA = "centaur-renaissance-research/0.1 (research probe)"
BATCH, TRIES = 100, 4


def main() -> None:
    """Write each harvested landscape's Wikidata creators to data/creators.csv."""
    qs = sorted(
        {r["p"].rsplit("/", 1)[1] for f in Path("dl/data").glob("landscapes-*.csv") for r in csv.DictReader(f.open())}
    )
    pairs = []
    for i in range(0, len(qs), BATCH):
        vals = " ".join(f"wd:{q}" for q in qs[i : i + BATCH])
        query = f"SELECT ?p ?c WHERE {{ VALUES ?p {{ {vals} }} ?p wdt:P170 ?c. }}"
        for attempt in range(TRIES):
            r = subprocess.run(
                ["curl", "-sf", "-A", UA, "--max-time", "90",
                 "https://query.wikidata.org/sparql?format=json&query=" + urllib.parse.quote(query)],
                capture_output=True,
            )  # fmt: skip
            if r.returncode == 0:
                break
            time.sleep(15 * (attempt + 1))
        else:
            raise RuntimeError(f"curl exit {r.returncode} on batch {i}")
        time.sleep(1)
        for b in json.loads(r.stdout)["results"]["bindings"]:
            pairs.append((b["p"]["value"].rsplit("/", 1)[1], b["c"]["value"].rsplit("/", 1)[1]))
    with Path("dl/data/creators.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["q", "creator"])
        w.writerows(sorted(set(pairs)))
    print(f"✅ {len(set(pairs))} painting-creator pairs for {len({p for p, _ in pairs})} of {len(qs)} paintings")


if __name__ == "__main__":
    main()
