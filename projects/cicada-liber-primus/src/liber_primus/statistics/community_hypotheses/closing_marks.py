"""Round #379: the marks that close units in the unsolved segments and the runes each closes, since a closing mark can
choose a unit's stream only if more than one kind closes units.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.community_hypotheses.closing_marks
"""

import re
import sys
from collections import Counter

from liber_primus.core import gematria as lp
from liber_primus.statistics.doublet_avoidance_rules.doublets_at_prime_sums import TEXTS


def main() -> None:
    """Count which marks close units in the unsolved segments and the runes each one closes."""
    text = "".join(TEXTS[i] for i in lp.UNSOLVED)
    marks = re.findall(r'[.&",;:!?]', text)
    runes: Counter[str] = Counter()
    for unit, mark in zip(re.split(r'[.&",;:!?]', text), marks, strict=False):
        runes[mark] += sum(ch in lp.IDX for ch in unit)
    print(
        f"python {sys.version.split()[0]}; #379 marks {Counter(marks).most_common()}; runes closed {runes.most_common()}"
    )


if __name__ == "__main__":
    main()
