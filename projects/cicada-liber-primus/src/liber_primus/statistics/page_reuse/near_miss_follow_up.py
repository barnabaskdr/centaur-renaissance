"""Round #517's follow-up, post hoc, on images 25 to 31 alone after part B's near miss: an empirical p from a fresh
null, the same with four times the restarts, each page left out in turn, the same on converged plants. No decoding.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.page_reuse.near_miss_follow_up
"""

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import english
from liber_primus.statistics.page_reuse import page_restart_depth as d
from liber_primus.statistics.shared_machinery import first_departure_battery as s1
from liber_primus.statistics.shared_machinery import page_alignment_battery as b

FRESH, STRONG = 4000, 1000


def main() -> None:
    """Rerun the near miss on images 25 to 31 with a fresh null, more restarts and leave-one-out."""
    b.rules_clean("517")
    c, lay = s1.unsolved()
    plan, order = d.scope_pages(lay), d.orders(lay)
    pages = plan["25-31"]
    scope = {"25-31": pages}
    for name, restarts, reps, seed in (("fresh", 8, FRESH, 61000), ("strong", 32, STRONG, 62000)):
        d.RESTARTS, d.REPS = restarts, reps
        real = d.fit(c, pages, order)
        n = d.null(c, lay.page, scope, order, seed)[:, 0]
        print(f"{name}: real {real:.4f}, z {(real - n.mean()) / n.std():.2f}, reps {len(n)},", end=" ")
        print(f"p {((n >= real).sum() + 1) / (len(n) + 1):.5f}", flush=True)
    d.RESTARTS, d.REPS = 8, 400
    bench = {}
    for g in pages:
        rest = [p for p in pages if p != g]
        real = d.fit(c, rest, order)
        n = d.null(c, lay.page, {"rest": rest}, order, 63000 + g)[:, 0]
        bench[g] = (rest, float(n.mean()), float(n.std()))
        print(f"without image {g + 2}: z {(real - n.mean()) / n.std():.2f}", flush=True)
    plain = np.concatenate([np.array(w) for w in english()])[: len(c)]
    saved = np.load(b.OUT / "r517_null.npz")
    j, bar = list(plan).index("25-31"), float(saved["bar"])
    rng = np.random.default_rng(64000)
    for form in (0, 3):
        done = 0
        while done < 5:
            q = d.plant(plain, pages, order, form, rng)
            if (d.fit(q, pages, order) - saved["mu"][j]) / saved["sd"][j] < bar:
                continue
            done += 1
            drop = [(d.fit(q, r, order) - m) / s for r, m, s in bench.values()]
            print(f"plant {d.FORMS[form]}: lowest {min(drop):.2f}, highest {max(drop):.2f}", flush=True)


if __name__ == "__main__":
    main()
