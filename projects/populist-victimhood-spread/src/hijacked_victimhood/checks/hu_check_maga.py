"""Exploratory rerun of hu_check.py after its frozen run: the frozen lexicon matched the Hungarian word "maga"
(himself, formal you) through a case-blind \\bMAGA\\b, so this run keeps every frozen rule but matches MAGA in
capitals only, on both sides. Not a confirmatory test. Arguments: none"""

import re

from hijacked_victimhood.census import orban_pilot as pilot
from hijacked_victimhood.checks import hu_check

CASE = r"(?-i:\bMAGA\b)"
hu_check.HU_FRAMES = hu_check.HU_FRAMES.replace(r"\bMAGA\b", CASE)  # ty: ignore[invalid-assignment] - patch lexicon
hu_check.US_FRAMES = pilot.US_FRAMES.replace(r"\bMAGA\b", CASE)  # ty: ignore[invalid-assignment] - patch lexicon

if __name__ == "__main__":
    if not re.findall(hu_check.HU_FRAMES, "maga a MAGA", flags=re.I) == ["MAGA"]:
        raise ValueError("failed check: re.findall(hu_check.HU_FRAMES, 'maga a MAGA', flags=re.I) == ['MAGA']")
    hu_check.main()
