"""Round #339: each unsolved cipher word minus or plus up to five runes of the previous cipher word (first or last
five, in order or reversed), cycled, scored by IoC against difference-permuted copies and a planted segment.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.key_schedule_models.previous_word_autokey
"""

import itertools
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

COPIES = 200
FORMS = ("first", "last", "first reversed", "last reversed")


def key(v: list[int], form: str) -> list[int]:
    """Return the previous word key from its first or last five runes, in order or reversed."""
    k = v[:5] if form.startswith("first") else v[-5:]
    return k[::-1] if form.endswith("reversed") else k


def ioc(segs: list[list[list[int]]], form: str, sign: int) -> float:
    """Return the IoC of each word minus or plus its previous-word key."""
    d = [
        (x - sign * k[j % len(k)]) % lp.N
        for ws in segs
        for v, w in itertools.pairwise(ws)
        for k in [key(v=v, form=form)]
        for j, x in enumerate(w)
    ]
    return lp.ioc(d)


def cut(stream: np.ndarray, lens: list[int]) -> list[list[int]]:
    """Cut a stream back into words of the given lengths."""
    ends = np.cumsum(lens)
    return [list(stream[e - n : e]) for e, n in zip(ends, lens, strict=True)]


def main() -> None:
    """Score each form against difference-permuted copies and a planted segment."""
    rng = np.random.default_rng(339)
    segs = [[list(w) for w in lp.segments()[i][0] if w] for i in lp.UNSOLVED]
    plain = [list(w) for w in lp.plain_segments()[3] if w]
    enc, prev = [], None
    for w in plain:
        k = key(v=prev, form="first") if prev else [0]
        c = [(x + k[j % len(k)]) % lp.N for j, x in enumerate(w)]
        enc.append(c)
        prev = c
    pv = ioc(segs=[enc], form="first", sign=1)
    real = {(f, s): ioc(segs=segs, form=f, sign=s) for f in FORMS for s in (1, -1)}
    null = []
    for _ in range(COPIES):
        cs = [
            cut(stream=dshuffle(np.array([r for w in ws for r in w]), rng=rng), lens=[len(w) for w in ws])
            for ws in segs
        ]
        null.append(max(ioc(segs=cs, form=f, sign=s) for f in FORMS for s in (1, -1)))
    nmax = max(null)
    line = (nmax + pv) / 2
    print(
        f"python {sys.version.split()[0]}; plant IoC {pv:.3f} (plaintext {lp.ioc([r for w in plain for r in w]):.3f})"
    )
    for (f, s), v in real.items():
        print(f"   {f}, sign {s:+d}: IoC {v:.4f}")
    best = max(real.values())
    print(
        f"#339 null max {nmax:.4f} (mean {np.mean(null):.4f}); line {line:.3f}; real max {best:.4f}; "
        f"gate {pv > nmax}; hit {pv > nmax and best >= line}"
    )


if __name__ == "__main__":
    main()
