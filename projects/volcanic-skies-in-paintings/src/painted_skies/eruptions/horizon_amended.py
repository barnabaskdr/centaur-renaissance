"""Rerun the horizon-band pooled and dose-response tests under docs/horizon-band.md's 2026-12-08 amendment: one
identity per painter across Commons and Tate, Tate works duplicating a Commons painting and Zerefos et al.'s works out.
Arguments: none (reads out/horizon-*.jsonl, out/creator_labels.json, out/zerefos/tate_match.csv)"""

import csv
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from painted_skies.eruptions.horizon_tests import Row, commons, dose_response, pooled, rows
from painted_skies.eruptions.within_painter import SEED
from painted_skies.measure.horizon_band import MATCH, TATE_CSV


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return " ".join(sorted(re.sub(r"[^a-z ]", "", s.replace(",", " ")).split()))


def unified_tate(c: dict[str, Row]) -> dict[str, Row]:
    """Map each kept Tate work to (year, painter, horizon log R/G) with painters keyed as in the Commons rows."""
    present = {p.removeprefix("wd:") for _, p, _ in c.values()}
    idx: dict[str, set[str]] = defaultdict(set)
    for q, names in json.loads(Path("out/creator_labels.json").read_text()).items():
        if q in present:
            for n in names:
                idx[_norm(n)].add(q)
    with TATE_CSV.open(encoding="utf-8-sig") as fh:
        meta = {r["accession_number"]: r for r in csv.DictReader(fh)}
    theirs = {r["acc"] for r in csv.DictReader(MATCH.open())}
    seen = {(p, y) for y, p, _ in c.values()}
    out: dict[str, Row] = {}
    joined, dup = set(), 0
    for a, r in rows("tate").items():
        m = meta[a]
        if a in theirs or not m["year"].isdigit():
            continue
        hit = idx.get(_norm(m["artist"]), set())
        painter = "wd:" + next(iter(hit)) if len(hit) == 1 else "tate:" + m["artistId"]
        if len(hit) == 1:
            joined.add(painter)
        if (painter, int(m["year"])) in seen:
            dup += 1
            continue
        out[a] = (int(m["year"]), painter, r["hlrg"])
    print(f"Tate: {len(out)} kept, {dup} same painter and year as a Commons painting dropped, "
          f"{len(theirs)} table accessions excluded, {len(joined)} painters joined to a Wikidata creator")  # fmt: skip
    return out


def main() -> None:
    """Print the amended pooled and dose-response horizon tests."""
    c = commons()
    t = unified_tate(c)
    print(f"horizon rows: Commons {len(c)}, Tate {len(t)}")
    pooled(data=c | t)
    dose_response(data=c | t, name="dose-response, Commons and Tate")
    print(f"seed {SEED}")


if __name__ == "__main__":
    main()
