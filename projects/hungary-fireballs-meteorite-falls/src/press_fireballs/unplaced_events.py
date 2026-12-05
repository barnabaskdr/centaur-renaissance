"""Count a decade event table's `unplaced` events and how many of them the primary count would need.
These sightings lose their place to the snippet, so the rule cannot count them. Usage: unplaced_events.py TSV
"""

import csv
import sys

LINE = 10


def main() -> None:
    """Print the unplaced events, unflagged and flagged, and the shortfall against the line."""
    with open(sys.argv[1], newline="") as fh:
        events = {r["event"]: r for r in csv.DictReader(fh, delimiter="\t")}.values()
    unflagged = sum(e["territory"] == "unplaced" and e["ball"] == "no" for e in events)
    flagged = sum(e["territory"] == "unplaced" and e["ball"] == "yes" for e in events)
    primary = sum(e["territory"] == "hungary" and e["ball"] == "no" for e in events)
    print(f"unplaced unflagged {unflagged}; unplaced flagged as ball lightning {flagged}")
    print(f"unplaced unflagged events needed in hungary to reach line {LINE}: {LINE - primary}")


if __name__ == "__main__":
    main()
