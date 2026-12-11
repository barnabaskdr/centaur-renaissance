"""Roadmap #109 on: #100's named-stream search on whole segments under another language's word model, trained on the
first two-thirds of an E6 text; controls plant 750-rune passages from its last third. Pooled-spread line from 3
copies per segment (#104). WORD_MODEL_LANGUAGE names it: latin, old-english or edda (#530's fit).
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.language_models.other_language_word_model
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.per_word_shift import text_streams_whole_segments as r104
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle


def edda() -> list[list[int]]:
    """Return the Poetic Edda in Bellows English as word rune lists."""
    return e6.words(e6.body("pg73533.txt"))


CORPORA = {"latin": e6.latin_text, "old-english": e6.old_english, "edda": edda}
COPIES, ALPHA, PASSAGE = 3, 0.01, 750


@cache
def split(language: str) -> tuple[list[list[int]], list[list[int]]]:
    """Return the language's model words (first two-thirds) and held-out words (last third)."""
    words = [w for w in CORPORA[language]() if w]
    return words[: 2 * len(words) // 3], words[2 * len(words) // 3 :]


@cache
def word_model(language: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return #095's log2 unigram, bigram and interpolated trigram tables of the language's model words."""
    u, b, t = np.full(lp.N, 0.1), np.full((lp.N, lp.N), 0.1), np.full((lp.N, lp.N, lp.N), 0.1)
    for w in split(language=language)[0]:
        for i, c in enumerate(w):
            u[c] += 1
            if i:
                b[w[i - 1], c] += 1
            if i > 1:
                t[w[i - 2], w[i - 1], c] += 1
    u, b, t = u / u.sum(), b / b.sum(axis=1, keepdims=True), t / t.sum(axis=2, keepdims=True)
    return np.log2(u), np.log2(0.7 * b + 0.3 * u), np.log2(0.6 * t + 0.3 * b[None] + 0.1 * u)


def use(language: str) -> None:
    # the shared scorer reads r95.word_model at call time; one language per process, set before any table is cached
    """Set the shared word model to a language for this process."""
    r95.word_model = lambda excl: word_model(language=language)  # ty: ignore[invalid-assignment]  — see above


def _work(item: tuple[str, str, int, int, np.ndarray, np.ndarray]) -> tuple:
    language, name, i, copy, c, widx = item
    use(language=language)
    sc, desc = r100.search(c=c, widx=widx, k=r95.streams()[name], excl=-1)
    return name, i, copy, sc, desc


def _control(item: tuple[str, int, int, str, int, str, int, str]) -> tuple[float, str]:
    language, seed, start, kname, off, form, woff, wname = item
    use(language=language)
    ks = r95.streams()
    words, n = [], 0
    for w in split(language=language)[1][start:]:
        if n + len(w) > PASSAGE:
            break
        words.append(w)
        n += len(w)
    p, widx = r100.whole(words=words)
    sign, kk = r91.FORMS[form]
    c, j = [], off
    for t, r in enumerate(p):
        if r == lp.F:
            c.append(lp.F)
            continue
        c.append(int(sign * (r + kk * ks[kname][j] + ks[wname][widx[t] + woff]) % lp.N))
        j += 1
    sc, desc = r100.search(c=np.array(c), widx=widx, k=ks[kname], excl=-1)
    return sc, f"control {seed}: held-out word {start} ({len(p)} runes), {kname} {form} offset {off} → {desc}"


def main() -> None:
    """Run the controls, then the named-stream search on whole segments under the chosen word model."""
    language = os.environ["WORD_MODEL_LANGUAGE"]
    rng = np.random.default_rng(3301)
    segs, ks = lp.segments(), r95.streams()
    texts, diffs = [], {}
    for i in lp.UNSOLVED:
        c, widx = r100.whole(words=segs[i][0])
        if len(c) >= r91.HEAD:
            diffs[i] = len(c) - len(segs[i][0])
            texts.append((i, -1, c, widx))
            texts += [(i, j, np.array(dshuffle(c=c, rng=rng), dtype=np.int64), widx) for j in range(COPIES)]
    held = split(language=language)[1]
    names = list(ks)
    plan = [
        (
            language,
            s,
            int(rng.integers(len(held) - PASSAGE)),
            names[rng.integers(len(names))],
            int(rng.integers(r95.OFFSETS)),
            list(r91.FORMS)[rng.integers(3)],
            int(rng.integers(1_000)),
            names[rng.integers(len(names))],
        )
        for s in range(r95.CONTROLS)
    ]
    model, _ = split(language=language)
    print(f"python {sys.version.split()[0]}; {language}: model words {len(model)}, held-out words {len(held)}")
    with ProcessPoolExecutor(max_workers=12) as pool:
        cf = [pool.submit(_control, p) for p in plan]
        wf = [pool.submit(_work, (language, n, i, j, c, w)) for n in ks for i, j, c, w in texts]
        ctrl, rows = [f.result() for f in cf], [f.result() for f in wf]
    q = 1 - ALPHA / len(diffs)
    maxima = {i: np.array([max(r[3] for r in rows if r[1] == i and r[2] == j) for j in range(COPIES)]) for i in diffs}
    lines = r104.pooled_lines(maxima=maxima, diffs=diffs, q=q)
    hits = 0
    for i in diffs:
        best = max((r for r in rows if r[1] == i and r[2] == -1), key=lambda r: r[3])
        hit = best[3] > lines[i]
        hits += hit
        print(
            f"   segment {i}: copy maxima {np.round(maxima[i], 3).tolist()}, line {lines[i]:.3f}; "
            f"real max {best[3]:.3f} ({best[0]} {best[4]}); hit {hit}"
        )
    top = max(lines.values())
    passed = sum(sc > top for sc, _ in ctrl)
    for sc, desc in ctrl:
        print(f"   {sc:.3f} {desc}; margin over the highest line {sc - top:.3f}")
    print(
        f"power gate: {passed} of {r95.CONTROLS} controls above the highest line {top:.3f}; test: {passed >= r95.GATE}"
    )
    print(f"{language} whole segments: searches {len(rows)}; real hits {hits} of {len(diffs)} segments")


if __name__ == "__main__":
    main()
