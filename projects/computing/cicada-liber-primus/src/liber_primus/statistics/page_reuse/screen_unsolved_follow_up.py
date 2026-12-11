"""Round #516's follow-up, post hoc: P2's screen on unsolved pages alone, since pooled flags may only part plaintext
from cipher; P1 with every red cluster of 10 dots or more, since the 13-dot rule missed some; each drawing's places.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.page_reuse.screen_unsolved_follow_up
"""

import csv

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.statistics.shared_machinery import page_alignment_battery as b


def main() -> None:
    """Rerun the screen on unsolved pages alone and with every red cluster of 10 dots or more."""
    b.rules_clean()
    rows = b.join(False)
    print("unsolved only:", b.screen([r for r in rows if r["solved"] == "0"]), flush=True)
    print("solved only:", b.screen([r for r in rows if r["solved"] == "1"]), flush=True)
    marks = np.load(lp.RESULTS / "r515" / "pages.npy", allow_pickle=True)
    wide = [
        {**r, "clusters": any(m[5] >= 10 for row in marks[int(r["image"])]["rows"] for m in row["marks"])} for r in rows
    ]
    un = [r for r in wide if r["solved"] == "0"]
    print("cluster pages, 10 or more:", [r["image"] for r in un if r["clusters"]], flush=True)
    sets = {k: v for k, v in b.sets_of(un).items() if k in ("cluster", "independent")}
    print(
        "P1 wider clusters:",
        b.boundary_test(b.residual(un, names=b.TEXT), sets=sets, rng=np.random.default_rng(5161), reps=b.REPS),
        flush=True,
    )
    with open(b.OUT / "figures.csv") as fh:
        figs = list(csv.DictReader(fh))
    for label in sorted({f["label"] for f in figs if f["label"] != "initial"}):
        here = [f for f in figs if f["label"] == label]
        print(label, [(int(f["image"]), f["side"][0], f["orient"]) for f in here])


if __name__ == "__main__":
    main()
