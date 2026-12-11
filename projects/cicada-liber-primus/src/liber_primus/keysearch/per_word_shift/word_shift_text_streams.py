"""Roadmap #092: one shift per word, k(j + o) for word j, from #086's 182 streams of the 13 texts in #077's tiers 1 and
2, at every offset and three forms. A 30-rune prefilter keeps the top offsets for the full 200-rune head; shared
rule, trials clause, one control.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.per_word_shift.word_shift_text_streams
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.book_codes_and_word_keys import tiered_book_codes as r77
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

PRE, TOP, CHUNK = 30, 8, 65_536


@cache
def _model() -> lp.NGram:
    return lp.NGram([[r for w in ws for r in w] for ws in lp.plain_segments()])


def streams() -> dict[str, np.ndarray]:
    """Return the text-derived key streams for tier 1 and 2 texts, forward and reversed."""
    one, two, _ = r77.tiers()
    out = {}
    for name, ws in {**one, **two}.items():
        for direction, w in (("", ws), (" reversed", [x[::-1] for x in ws[::-1]])):
            for t, k in k1.transforms(ws=w).items():
                out[f"{name}{direction} :: {t}"] = k.astype(np.int64)
    return out


def search(c: np.ndarray, widx: np.ndarray, k: np.ndarray, model: lp.NGram) -> tuple[float, str]:
    """Return the best full-head score over the prefilter's top offsets and every form."""
    n = len(k) - int(widx[-1])
    if n <= 0:
        return -99.0, "stream shorter than the head's words"
    best = (-99.0, "")
    for form, (sign, ks) in r91.FORMS.items():
        scores = np.empty(n)
        for a in range(0, n, CHUNK):
            offs = np.arange(a, min(a + CHUNK, n))
            p = (sign * c[None, :PRE] - ks * k[widx[None, :PRE] + offs[:, None]]) % lp.N
            scores[a : a + len(offs)] = model.score_batch(p)
        top = np.argsort(-scores)[:TOP]
        p = (sign * c[None, :] - ks * k[widx[None, :] + top[:, None]]) % lp.N
        full = model.score_batch(p)
        j = int(np.argmax(full))
        if full[j] > best[0]:
            best = (float(full[j]), f"{form} offset {int(top[j])} :: {lp.latin(list(p[j][:30]))}")
    return best


def _work(item: tuple[str, np.ndarray, list[tuple]]) -> list[tuple]:
    name, k, heads = item
    rows = []
    for i, c, cn, widx in heads:
        real, desc = search(c=c, widx=widx, k=k, model=_model())
        null, _ = search(c=cn, widx=widx, k=k, model=_model())
        rows.append((real, null, name, i, desc))
    return rows


def control(k: np.ndarray) -> None:
    """Plant a per-word Liber AL word-sum control at offset 1234 and report whether it hits."""
    plain = lp.plain_segments()
    model = lp.NGram([[r for w in ws for r in w] for n, ws in enumerate(plain) if n != 3])
    p, widx = r91.head(words=plain[3])
    c = (p + k[widx + 1234]) % lp.N
    sc, desc = search(c=c, widx=widx, k=k, model=model)
    print(f"control per-word Liber AL word GP sums, offset 1234: {sc:.3f} ({desc[:40]}); hit {sc >= r91.HIT}")


def main() -> None:
    """Run the control, then search every text stream on the heads and their permuted copies."""
    rng = np.random.default_rng(3301)
    segs = lp.segments()
    ks = streams()
    print(f"python {sys.version.split()[0]}; streams {len(ks)}; offsets {sum(len(k) for k in ks.values())}")
    control(k=ks["Crowley, Liber AL :: word GP sum"])
    heads = []
    for i in lp.UNSOLVED:
        c, widx = r91.head(words=segs[i][0])
        if len(c) == r91.HEAD:
            heads.append((i, c, np.array(dshuffle(c=c, rng=rng), dtype=np.int64), widx))
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(_work, [(name, k, heads) for name, k in ks.items()]) for r in rs]
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(
        f"#092 per-word text keys: searches {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}; "
        f"real hits {int((real >= r91.HIT).sum())}, null hits {int((null >= r91.HIT).sum())}; "
        f"trials clause (real max > null max): {real.max() > null.max()}"
    )
    for r in sorted(rows, reverse=True)[:6]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[2]} | segment {r[3]} {r[4]}")


if __name__ == "__main__":
    main()
