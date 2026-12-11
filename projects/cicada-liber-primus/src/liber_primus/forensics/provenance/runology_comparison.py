"""Roadmap #005.4: does the Gematria Primus follow specialist Old English runology or a generic 2012 web summary? Its
rune order and Latin values are compared with the futhorc table of English Wikipedia's 'Anglo-Saxon runes' as
archived on 24 February 2012, before the Gematria Primus appeared in January 2013.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.provenance.runology_comparison
"""

import hashlib
import html
import re
from urllib.request import urlopen

from liber_primus.core import gematria as lp

SNAPSHOT = "https://web.archive.org/web/20120224034636id_/https://en.wikipedia.org/wiki/Anglo-Saxon_runes"


def table_rows(page: str) -> list[tuple[str, str, str]]:
    """Return the rune, name and value cells of each futhorc table row in the archived page."""
    start = page.index('<table class="wikitable')
    table = page[start : page.index("</table>", start)]
    rows = []
    for tr in table.split("<tr")[2:]:
        cells = [
            re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", c.partition(">")[2]))).strip()
            for c in tr.split("<td")[1:]
        ]
        if len(cells) >= 5:
            rows.append((cells[1], cells[2], cells[4]))
    return rows


def main() -> None:
    """Fetch the 2012 snapshot and compare its futhorc order and values with the Gematria Primus."""
    with urlopen(SNAPSHOT, timeout=60) as r:
        raw = r.read()
    print(f"snapshot {SNAPSHOT}\n  {len(raw)} bytes, sha256 {hashlib.sha256(raw).hexdigest()}")
    rows = table_rows(page=raw.decode("utf-8", errors="replace"))
    print(f"futhorc table rows: {len(rows)}")
    agree = 0
    for i, (ucs, name, translit) in enumerate(rows):
        gp = f"{lp.RUNES[i]} {lp.LATIN[i]}" if i < lp.N else "(not in the Gematria Primus)"
        same = i < lp.N and ucs == lp.RUNES[i]
        agree += same
        print(f"  {i:2d} {ucs:2s} {name:10s} {translit:14s} | GP {gp} {'same rune' if same else ''}")
    print(f"Gematria Primus runes in the table's order at the same position: {agree} of {lp.N}")


if __name__ == "__main__":
    main()
