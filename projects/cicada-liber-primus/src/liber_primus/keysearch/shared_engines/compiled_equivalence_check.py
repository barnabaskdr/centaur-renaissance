"""Roadmap #114's equivalence check: #099's and #104's numpy programmes against #114's compiled ones on every unsolved
segment, three forms and two streams, under the word model WORD_MODEL_LANGUAGE names (english, latin or old-
english).
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.shared_engines.compiled_equivalence_check
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.language_models import other_language_word_model as r109
from liber_primus.keysearch.per_word_shift import text_streams_interrupters as r99
from liber_primus.keysearch.per_word_shift import text_streams_marginal_scorer as r96
from liber_primus.keysearch.per_word_shift import text_streams_whole_segments as r104
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100
from liber_primus.keysearch.shared_engines import compiled_prefilter as r114

TOLERANCE, PREFIXES, SPARSE = 1e-9, (30, 45, 60), 100


def _check(item: tuple[str, int, str, str]) -> tuple[str, int, str, str, float]:
    language, seg, form, name = item
    if language != "english":
        r109.use(language=language)
    k = r96.streams()[name]
    c, widx = r100.whole(words=lp.segments()[seg][0])
    worst = 0.0
    for pre in PREFIXES:
        a = r99.programme(c=c[:pre], widx=widx[:pre], k=k, form=form, offs=np.arange(r99.CHUNK), excl=-1)
        b = r114.programme(c=c[:pre], widx=widx[:pre], k=k, form=form, lo=0, hi=r99.CHUNK, excl=-1)
        worst = max(worst, float(np.abs(a - b).max()))
    offs = np.sort(np.random.default_rng(seg).choice(len(k) - len(c), SPARSE, replace=False))
    a = r104.programme_at(c=c, widx=widx, k=k, form=form, offs=offs, excl=-1)
    b = r114.programme_at(c=c, widx=widx, k=k, form=form, offs=offs, excl=-1)
    return language, seg, form, name, max(worst, float(np.abs(a - b).max()))


def main() -> None:
    """Compare numpy and compiled scores per segment, form and stream; print the worst differences."""
    language = os.environ["WORD_MODEL_LANGUAGE"]
    ks = r96.streams()
    names = (
        next(n for n in ks if 100_000 < len(ks[n]) < 200_000),
        next(n for n in ks if len(ks[n]) > 1_000_000),
    )
    segs = [i for i in lp.UNSOLVED if len(r100.whole(words=lp.segments()[i][0])[0]) >= r91.HEAD]
    plan = [(language, i, form, name) for i in segs for form in r91.FORMS for name in names]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(_check, plan))
    worst = max(r[4] for r in rows)
    for r in sorted(rows, key=lambda r: -r[4])[:3]:
        print(f"   {r[0]} segment {r[1]} {r[2]} {r[3]}: max |difference| {r[4]:.2e}")
    print(f"{language}: {len(rows)} checks; max |difference| {worst:.2e}; equivalent: {worst < TOLERANCE}")


if __name__ == "__main__":
    main()
