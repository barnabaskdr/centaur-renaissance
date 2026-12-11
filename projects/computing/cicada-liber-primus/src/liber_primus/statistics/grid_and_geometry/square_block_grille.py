"""Round #282: whether any unsolved page or segment holds a square number of runes, and whether its lines form a square
block, as a turning grille over the page would need.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.grid_and_geometry.square_block_grille
"""

import math
import re

from liber_primus.core import gematria as lp

TEXTS = lp.IDDQD.read_text(encoding="utf-8")
TEXTS = TEXTS[TEXTS.index("\n\n", TEXTS.index("Page")) :].split("$")[:-1]


def count(s: str) -> int:
    """Count the runes in a text."""
    return sum(c in lp.IDX for c in s)


def main() -> None:
    """List every unsolved page or segment with a square rune count and test its line block."""
    units = []
    for i in lp.UNSOLVED:
        units.append((f"segment {i}", TEXTS[i]))
        units += [(f"segment {i} page {n}", pg) for n, pg in enumerate(TEXTS[i].split("%")) if count(pg)]
    squares = 0
    for name, s in units:
        n = count(s)
        side = math.isqrt(n)
        lines = [count(ln) for ln in re.split(r"[/%]", s) if count(ln)]
        block = len(set(lines)) == 1 and len(lines) == side
        if side * side == n:
            squares += 1
            print(f"   {name}: {n} runes = {side}²; lines {len(lines)} of {sorted(set(lines))}; square block {block}")
    print(f"#282 turning grille: units {len(units)}; square counts {squares}")


if __name__ == "__main__":
    main()
