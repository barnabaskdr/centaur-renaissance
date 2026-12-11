"""Roadmap #111: the rank of the true offset under #099's prefilter at 30, 45 and 60 runes, for #096's text streams
planted in held-out Latin or Old English passages under that language's word model, and the cost of each stage.
WORD_MODEL_LANGUAGE names the language; one process per language keeps the cached tables to one model.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.scoring_floors.language_prefilter_ranks
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.language_models import other_language_word_model as r109
from liber_primus.keysearch.per_word_shift import text_streams_interrupters as r99
from liber_primus.keysearch.per_word_shift import text_streams_marginal_scorer as r96
from liber_primus.keysearch.per_word_shift import text_streams_whole_segments as r104
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95

LENGTHS, PLANTS, LONG = (30, 45, 60), 10, 100_000


def planted(language: str, start: int, kname: str, off: int, form: str, woff: int, wname: str) -> tuple:
    """Return a held-out passage enciphered under the stream at the offset, with a named stream's per-word shift."""
    k, named = r96.streams()[kname], r95.streams()
    words, n = [], 0
    for w in r109.split(language=language)[1][start:]:
        if n + len(w) > r109.PASSAGE:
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
        c.append(int(sign * (r + kk * k[j] + named[wname][widx[t] + woff]) % lp.N))
        j += 1
    return np.array(c), widx


def _rank(item: tuple) -> tuple:
    language, seed, start, kname, off, form, woff, wname = item
    r109.use(language=language)
    k = r96.streams()[kname]
    c, widx = planted(language=language, start=start, kname=kname, off=off, form=form, woff=woff, wname=wname)
    n = len(k) - len(c)
    allowed = max(r99.TOP, int(np.ceil(r99.TOP * n / 10_000)))
    out, pre = [], np.empty(0)
    for length in LENGTHS:
        t = time.time()
        pre = np.concatenate(
            [
                r99.programme(
                    c=c[:length], widx=widx[:length], k=k, form=form, offs=np.arange(a, min(a + r99.CHUNK, n)), excl=-1
                )
                for a in range(0, n, r99.CHUNK)
            ]
        )
        out.append((length, int((pre > pre[off]).sum()), (time.time() - t) * 14_000 / n))
    top = np.sort(np.argsort(-pre)[:allowed])
    t = time.time()
    r104.programme_at(c=c, widx=widx, k=k, form=form, offs=top, excl=-1)
    return seed, kname, n, allowed, out, time.time() - t


def main() -> None:
    """Plant text streams in held-out passages and report the true offset's rank and cost per stage."""
    language = os.environ["WORD_MODEL_LANGUAGE"]
    rng = np.random.default_rng(3301)
    ks, held, wnames = r96.streams(), r109.split(language=language)[1], list(r95.streams())
    pools = ([s for s in ks if len(ks[s]) > LONG + 1_000], [s for s in ks if len(ks[s]) > 2_000])
    plan = []
    for s in range(PLANTS):
        fit = pools[s % 2]
        kname = fit[rng.integers(len(fit))]
        plan.append(
            (
                language,
                s,
                int(rng.integers(len(held) - r109.PASSAGE)),
                kname,
                int(rng.integers(len(ks[kname]) - 1_000)),
                list(r91.FORMS)[rng.integers(3)],
                int(rng.integers(1_000)),
                wnames[rng.integers(len(wnames))],
            )
        )
    with ProcessPoolExecutor(max_workers=10) as pool:
        rows = list(pool.map(_rank, plan))
    print(f"{language}: {PLANTS} planted passages")
    for seed, kname, n, allowed, out, cost in rows:
        ranks = ", ".join(f"{ln} runes rank {r} ({c:.2f} s per 14,000)" for ln, r, c in out)
        print(f"   control {seed}: {kname}, {n} offsets, allowed {allowed}: {ranks}; top-list programme {cost:.1f} s")
    for i, length in enumerate(LENGTHS):
        ok = all(out[i][1] < allowed for _, _, _, allowed, out, _ in rows)
        print(f"{language} prefilter {length} runes: all {PLANTS} within the scaled top list: {ok}")


if __name__ == "__main__":
    main()
