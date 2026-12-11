"""Roadmap #079: Wilson's The New Inquisition as #008.2 streams on heads and mid windows, and as word and letter book
codes through the shared engine at tier 2's share of the family-wise alpha.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_running_keys.wilson_new_inquisition
"""

import re
import sys

from liber_primus.bounds.additive_keys.rarest_step_bound import words
from liber_primus.keysearch.book_running_keys import zen_buddhism_text as r75
from liber_primus.keysearch.shared_engines import book_code_engine as bookcode
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

NAME = "Wilson, The New Inquisition (1986)"
TEXT = k1.KT / "new_inquisition.txt"
ALPHA = 0.01 * 0.25


def wilson() -> str:
    """Return the scan's text with running heads and page-number lines dropped and line-end hyphens joined."""
    t = re.sub(r"(?m)^\s*(\d+\s+)?The New Inquisition(\s+\d+)?\s*$", "", TEXT.read_text(encoding="utf-8"))
    t = re.sub(r"(?m)^\s*\d+\s*$", "", t)
    return re.sub(r"(?<=[a-z])-[ \t]*\n\s*(?=[a-z])", "", t)


def main() -> None:
    """Run the book-code controls, then the stream and book-code searches on the Wilson text."""
    ws = [w for w in words(text=wilson()) if w]
    print(f"python {sys.version.split()[0]}; {NAME}: {sum(map(len, ws))} runes, {len(ws)} words")
    if not bookcode.controls():
        raise SystemExit("book-code controls failed")
    r75.streams(name=NAME, ws=ws, ctrl=k1.controls()["K2"])
    bookcode.tier(label="#079.2 book codes", texts={NAME: ws}, alpha=ALPHA)


if __name__ == "__main__":
    main()
