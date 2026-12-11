"""Roadmap #018.5: the unsolved pages besides page 48 whose 11 x 11 sums hit a 3301 number, read as page 48 was: rows,
columns and borders as repeating keys under the skip and F rules. The centred 5 x 5 grille is a set of positions,
the same for every page, so #016.3b already ran it.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.grid_and_square_ciphers.other_page_square_sums
"""

import sys
from concurrent.futures import ProcessPoolExecutor

from liber_primus.keysearch.grid_and_square_ciphers import page_square_row_column_key as t21
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.prime_numerology import prime_validator_power as u1

PAGES = ((7, 1), (9, 0), (13, 5), (14, 6))  # #016.3c's hits, as (segment, page within segment)


def main() -> None:
    """Read each page whose square sums hit a 3301 number as page 48 was read."""
    print(f"python {sys.version.split()[0]}; hit at ≥ {k1.HIT}")
    ctrl = k1.controls()["K5"]
    pages = {s: ps for s, ps in u1.t22_pages().items() if any(len(p) >= 121 for p in ps)}
    with ProcessPoolExecutor(max_workers=12) as pool:
        for s, n in PAGES:
            m = pages[s][n][:121].reshape(11, 11)
            ks = u1.line_keys(m) | t21.keys(m)
            for rule, work in (("skip rule", k1._work_cyclic), ("F rule", t21._work_f)):
                rows = [r for rs in pool.map(work, ks.items(), chunksize=8) for r in rs]
                k1.report(
                    label=f"W5 segment {s} page {n} rows, columns and borders, {rule} ({len(ks)})", rows=rows, ctrl=ctrl
                )


if __name__ == "__main__":
    main()
