"""Roadmap #105: the rank of the true offset under #099's prefilter at 60, 100, 150 and 200 runes, for #104's three
failed controls and the same keys planted in segment 3; the shortest length ranking all three within 8 per 10,000
offsets is chosen.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.scoring_floors.prefilter_true_offset_ranks
"""

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.per_word_shift import text_streams_interrupters as r99
from liber_primus.keysearch.per_word_shift import text_streams_marginal_scorer as r96
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100

LENGTHS = (60, 100, 150, 200)
FAILED = (
    (2, "Hofstadter, Gödel, Escher, Bach :: rune", "c = p - k", 210_872),
    (2, "Guest, Mabinogion :: rune", "c = k - p", 127_193),
    (2, "Zen Buddhism (Peter Pauper 1959) :: prime", "c = p + k", 26_998),
)


def planted(seg: int, kname: str, form: str, off: int) -> tuple[np.ndarray, np.ndarray]:
    """Return a control's ciphertext and word indices, every plaintext F an interrupter, with no per-word shift."""
    k = r96.streams()[kname]
    p, widx = r100.whole(words=lp.plain_segments()[seg])
    sign, kk = r91.FORMS[form]
    c, j = [], off
    for r in p:
        if r == lp.F:
            c.append(lp.F)
            continue
        c.append(int(sign * (r + kk * k[j]) % lp.N))
        j += 1
    return np.array(c), widx


def rank(item: tuple[int, str, str, int, int]) -> tuple:
    """Return the true offset's prefilter rank, allowed rank, score and cost for one control."""
    seg, kname, form, off, length = item
    k = r96.streams()[kname]
    c, widx = planted(seg=seg, kname=kname, form=form, off=off)
    n = len(k) - len(c)
    t = time.time()
    pre = np.concatenate(
        [
            r99.programme(
                c=c[:length], widx=widx[:length], k=k, form=form, offs=np.arange(a, min(a + r99.CHUNK, n)), excl=seg
            )
            for a in range(0, n, r99.CHUNK)
        ]
    )
    cost = (time.time() - t) * 14_000 / n
    allowed = max(8, int(np.ceil(8 * n / 10_000)))
    return seg, kname, length, n, int((pre > pre[off]).sum()), allowed, float(pre[off]), cost


def main() -> None:
    """Rank the failed controls at each length and print which lengths stay within the allowed list."""
    items = [(seg, kname, form, off, length) for seg, kname, form, off in FAILED for length in LENGTHS]
    items += [(3, kname, form, off, LENGTHS[0]) for _, kname, form, off in FAILED]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(rank, items))
    for seg, kname, length, n, r, allowed, sc, cost in rows:
        print(
            f"   segment {seg}, {kname}, {length} runes: true offset rank {r} of {n} (allowed {allowed}, "
            f"within {r < allowed}); score {sc:.3f}; {cost:.2f} s per 14,000 offsets"
        )
    for length in LENGTHS:
        ok = all(r < allowed for seg, _, ln, _, r, allowed, *_ in rows if seg == 2 and ln == length)
        print(f"prefilter {length} runes: all three within the scaled top list: {ok}")


if __name__ == "__main__":
    main()
