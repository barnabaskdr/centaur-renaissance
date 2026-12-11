"""Re-derive the bet's headline counts from data/sightings.yaml, so no prose carries a hand-kept number.
Counts rows with counted: true, then each alt row (a different reading call would count it) alone and all together;
1908 rows are keyed by place, 1883-84 by night.
"""

import sys
from collections import defaultdict
from pathlib import Path

import yaml

TUNGUSKA = ("1908-06-30", "1908-07-03")


def _glow(rows: list[dict]) -> str:
    pairs = {(r["place"], str(r["night"])) for r in rows if r["night"] and not str(r["night"]).startswith("1908")}
    return f"{len({n for _, n in pairs})} nights, {len(pairs)} pairs, {len({p for p, _ in pairs})} places"


def main() -> None:
    """Print the 1883-84 nights and place-night pairs and the 1908 sites, each with its distinct members."""
    rows = yaml.safe_load(Path(sys.argv[1] if len(sys.argv) > 1 else "data/sightings.yaml").read_text())
    kept = [r for r in rows if r.get("counted")]
    alts = [r for r in rows if r.get("alt")]
    glow = [r for r in kept if not (r["night"] and TUNGUSKA[0] <= str(r["night"]) <= TUNGUSKA[1])]
    bright = [r for r in kept if r["night"] and TUNGUSKA[0] <= str(r["night"]) <= TUNGUSKA[1]]
    nights = sorted({str(r["night"]) for r in glow if r["night"]})
    pairs = sorted({(r["place"], str(r["night"])) for r in glow if r["night"]})
    undated = [r["place"] for r in glow if not r["night"]]
    sites = sorted({r["place"] for r in bright})
    by_night: dict[str, list[str]] = defaultdict(list)
    for place, night in pairs:
        by_night[night].append(place)
    print(
        f"1883-84 afterglows: {len(nights)} placed nights, {len(pairs)} place-night pairs, "
        f"{len({p for p, _ in pairs})} places; earliest night {nights[0]}, latest {nights[-1]}"
    )
    for night in nights:
        print(f"  {night}  {len(by_night[night])}  {', '.join(sorted(by_night[night]))}")
    if undated:
        print(f"  counted but undated: {', '.join(undated)}")
    for r in alts:
        print(f"  with {r['place']} {r['night']} ({r['alt']}): {_glow([*kept, r])}")
    print(f"  with all {len(alts)} alternatives: {_glow(kept + alts)}")
    for r in alts:
        if "alt_place" in r:
            moved = [a | {"place": r["alt_place"]} if a is r else a for a in alts]
            print(f"  with all {len(alts)}, {r['place']} at {r['alt_place']}: {_glow(kept + moved)}")
    late = [r for r in alts if str(r["night"]) >= "1884"]
    print(f"1884 placed dates: {len([n for n in nights if n >= '1884'])}; with {', '.join(r['place'] for r in late)}: "
          f"{len({str(r['night']) for r in glow + late if r['night'] and str(r['night']) >= '1884'})}")  # fmt: skip
    print(f"1908 bright nights: {len(sites)} placed sites: {', '.join(sites)}")


if __name__ == "__main__":
    main()
