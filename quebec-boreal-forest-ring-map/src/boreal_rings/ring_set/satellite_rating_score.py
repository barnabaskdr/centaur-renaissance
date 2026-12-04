"""Score the author's satellite ratings of the 72 shuffled views against his lidar labels by the frozen Siberia line:
usable if he marks a ring in at least 12 of the 24 lidar-ring views and in at most 5 of the 48 lidar-empty ones.
Usage: satellite_rating_score.py RATINGS_CSV"""

import csv
import json
import sys

LINE_HITS, LINE_FALSE = 12, 5


def _ring_views(path: str) -> set[str]:
    return {r["dot"] for r in csv.DictReader(open(path)) if r["verdict"] == "ring"}


def main(ratings: str) -> None:
    """Print the hit and false-call counts and the verdict."""
    source = {v["view"]: v["source"] for v in json.load(open("data/new-views-meta.json"))}
    truth = _ring_views("data/ring-confirm-field.csv") | _ring_views("data/ring-confirm-patch2.csv")
    rows = list(csv.DictReader(open(ratings)))
    rated = {r["dot"] for r in rows if r["reviewed"] == "1"}
    marked = {r["dot"] for r in rows if r["verdict"] == "ring" and r["reviewed"] == "1"}
    ring = {m for m, s in source.items() if s in truth}
    empty = set(source) - ring
    hits, false = len(marked & ring), len(marked & empty)
    print(f"rated {len(rated)} of {len(source)}; lidar-ring views {len(ring)}, lidar-empty {len(empty)}")
    print(f"rings marked in {hits} of {len(ring)} ring views and {false} of {len(empty)} empty views")
    if len(rated) < len(source):
        print("verdict: not scored (unrated views remain)")
    else:
        print(f"verdict: {'usable' if hits >= LINE_HITS and false <= LINE_FALSE else 'not usable'}")


if __name__ == "__main__":
    main(ratings=sys.argv[1])
