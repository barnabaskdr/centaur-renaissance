"""Count distinct events in a decade's event table, per docs/fireball_rule.md or docs/fireball_rule_1880s.md.
Columns: event, date, place, territory, ball (yes or no), paper, paper_date, note. Usage: decade_event_count.py TSV
"""

import csv
import re
import sys

LINE = 10


def main() -> None:
    """Print the primary and secondary counts and the primary count's outcome against the line."""
    with open(sys.argv[1], newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    events = [
        e for e in {r["event"]: r for r in rows}.values() if re.match(r"^\d{4}-\d{2}", e["date"])
    ]  # dated: a month at least
    primary = sum(e["territory"] == "hungary" and e["ball"] == "no" for e in events)
    flagged = sum(e["territory"] == "hungary" and e["ball"] == "yes" for e in events)
    secondary = sum(e["territory"] in ("hungary", "successor") and e["ball"] == "no" for e in events)
    print(f"reports {len(rows)}; distinct events {len(events)}")
    print(
        f"primary hungary unflagged {primary} against line {LINE}: {'criterion met' if primary < LINE else 'not met'}"
    )
    print(f"hungary flagged as ball lightning {flagged}; hungary plus successor unflagged {secondary}")


if __name__ == "__main__":
    main()
