"""Roadmap #156: #150's three per-word sign rules replanted from three fresh plan seeds and searched blind by #135's
skip search, to tell whether index parity's 6 of 8 was chance; a rule is covered at 21 of 24 above -4.908.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.sign_rules.sign_rules_fresh_seeds
"""

import sys
from concurrent.futures import ProcessPoolExecutor

from scipy.stats import fisher_exact

from liber_primus.keysearch.planted_controls import red_team_blind_test as r139
from liber_primus.keysearch.planted_controls import red_team_sign_layer as r150
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

SEEDS, RULES, COVERED = (156, 157, 158), r150.MECHANISMS[1:4], 21


def main() -> None:
    """Search every replanted control blind and count, per rule, those above the line."""
    items = [i for s in SEEDS for i in r150.plan(seed=s) if i[1] in RULES]
    print(f"python {sys.version.split()[0]}; seeds {SEEDS}; controls {len(items)}; line {r139.LINE}", flush=True)
    with ProcessPoolExecutor(max_workers=ws.WORKERS_GPU) as pool:
        res = list(pool.map(r150._run, items))
    found = {}
    for item, (sc, _) in zip(items, res, strict=True):
        print(f"   {item[1]:13s} control {item[0]}: segment {item[2]}, {item[3]} :: {item[4]} {item[6]} → {sc:.3f}")
        found.setdefault(item[1], []).append(sc > r139.LINE)
    for rule in RULES:
        print(
            f"{rule}: {sum(found[rule])} of {len(found[rule])} above {r139.LINE}; "
            f"covered: {sum(found[rule]) >= COVERED}"
        )
    idx, rest = found[RULES[0]], found[RULES[1]] + found[RULES[2]]
    table = [[sum(idx), len(idx) - sum(idx)], [sum(rest), len(rest) - sum(rest)]]
    print(
        f"index parity against the other two rules: one-sided Fisher p {fisher_exact(table, alternative='less')[1]:.3f}"
    )


if __name__ == "__main__":
    main()
