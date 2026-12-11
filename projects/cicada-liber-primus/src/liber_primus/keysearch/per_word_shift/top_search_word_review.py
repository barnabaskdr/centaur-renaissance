"""Roadmap #100's review pass: the top three real searches decoded word by word, each word's interrupters and first
rune taken at their best, beside the same decoder's best offset on two difference-permuted copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.per_word_shift.top_search_word_review
"""

from itertools import combinations

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.per_word_shift import text_streams_interrupters as r99
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

TOP = (("primes", 7, "c = p + k", 5345), ("phi(primes)", 7, "c = p + k", 5345), ("phi(n)", 7, "c = k - p", 13082))


def candidates(c: np.ndarray, *, pos: np.ndarray, inter: tuple[int, ...], k: np.ndarray, form: str, off: int):
    """Return a word's 29 candidate decodes at one offset and each one's log2-likelihood."""
    lu, lb, lt = r95.word_model(excl=-1)
    sign, ks = r91.FORMS[form]
    free = [t for t in pos if t not in inter]
    runes = np.full((lp.N, len(pos)), lp.F, dtype=np.int64)
    if free:
        idx = np.array([t - sum(i < t for i in inter) for t in free]) + off
        rel = np.concatenate([[0], np.cumsum((sign * np.diff(c[free]) - ks * np.diff(k[idx])) % lp.N)])
        runes[:, [int(np.flatnonzero(pos == t)[0]) for t in free]] = (np.arange(lp.N)[:, None] + rel[None, :]) % lp.N
    ll = lu[runes[:, 0]]
    if len(pos) > 1:
        ll = ll + lb[runes[:, 0], runes[:, 1]]
    if len(pos) > 2:
        ll = ll + lt[runes[:, :-2], runes[:, 1:-1], runes[:, 2:]].sum(axis=1)
    return runes, ll


def decode(c: np.ndarray, *, widx: np.ndarray, k: np.ndarray, form: str, off: int) -> tuple[float, str]:
    """Return the programme's score at one offset and its best word-by-word decode, interrupters in brackets."""
    dp = {0: (0.0, [])}
    ndiff = 0
    for j in np.unique(widx):
        pos = np.flatnonzero(widx == j)
        ndiff += len(pos) - 1
        fs = [int(t) for t in pos if c[t] == lp.F]
        new: dict[int, tuple[float, list]] = {}
        for s, (tot, words) in dp.items():
            for r in range(len(fs) + 1):
                for inter in combinations(fs, r):
                    if off - s < 0:
                        continue
                    runes, ll = candidates(c=c, pos=pos, inter=inter, k=k, form=form, off=off - s)
                    mx = ll.max()
                    sc = tot + mx + np.log2(np.exp2(ll - mx).sum()) if len(pos) > len(inter) else tot + ll[0]
                    if sc > new.get(s + r, (-np.inf, []))[0]:
                        w = "".join(
                            f"({lp.LATIN[x]})" if t in inter else lp.LATIN[x]
                            for t, x in zip(pos, runes[int(np.argmax(ll))], strict=True)
                        )
                        new[s + r] = (sc, [*words, w])
        dp = new
    tot, words = max(dp.values(), key=lambda v: v[0])
    return tot / ndiff, " ".join(words)


def main() -> None:
    """Decode each top search word by word and print it beside its two permuted copies."""
    segs, ks = lp.segments(), r95.streams()
    for name, seg, form, off in TOP:
        c, widx = r100.whole(words=segs[seg][0])
        k = ks[name]
        sc, text = decode(c=c, widx=widx, k=k, form=form, off=off)
        check = float(r99.programme(c=c, widx=widx, k=k, form=form, offs=np.array([off]), excl=-1)[0])
        print(f"REAL {name} segment {seg} {form} offset {off}: {sc:.3f} (programme {check:.3f})\n   {text[:700]}\n")
        for seed in (1, 2):
            cn = np.array(dshuffle(c=c, rng=np.random.default_rng(seed)), dtype=np.int64)
            offs = np.arange(min(r95.OFFSETS, len(k) - len(c)))
            o = int(np.argmax(r99.programme(c=cn, widx=widx, k=k, form=form, offs=offs, excl=-1)))
            sc, text = decode(c=cn, widx=widx, k=k, form=form, off=o)
            print(f"PERMUTED {seed}: best offset {o}: {sc:.3f}\n   {text[:700]}\n")


if __name__ == "__main__":
    main()
