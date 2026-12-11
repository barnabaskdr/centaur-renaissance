"""Roadmap #112 on: #106's text-stream search on whole segments under another language's word model (#109), with #111's
prefilter length for that language and controls planted in its held-out passages as #111 built them. From #114 both
programmes are #114's compiled ones. WORD_MODEL_LANGUAGE names it: latin or old-english.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.language_models.text_streams_other_language
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.language_models import other_language_word_model as r109
from liber_primus.keysearch.per_word_shift import text_streams_interrupters as r99
from liber_primus.keysearch.per_word_shift import text_streams_marginal_scorer as r96
from liber_primus.keysearch.per_word_shift import text_streams_whole_segments as r104
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95
from liber_primus.keysearch.scoring_floors import language_prefilter_ranks as r111
from liber_primus.keysearch.shared_engines import compiled_prefilter as r114
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

COPIES, ALPHA = 3, 0.01
PREFILTER = {"latin": 30, "old-english": 45}
# the compiled prefilter holds one row per offset and interrupter subset in memory, so long streams go in chunks
CHUNK, SPLIT = 131_072, 100_000
OUT = lp.RESULTS / "keysearch"


def search(c: np.ndarray, widx: np.ndarray, k: np.ndarray, pre: int) -> tuple[float, str]:
    """Return the best whole-segment score over the prefilter's scaled top offsets and every form."""
    n = len(k) - len(c)
    best = (-99.0, "")
    for form in r91.FORMS:
        score = np.concatenate(
            [
                r114.programme(c=c[:pre], widx=widx[:pre], k=k, form=form, lo=a, hi=min(a + CHUNK, n), excl=-1)
                for a in range(0, n, CHUNK)
            ]
        )
        top = np.sort(np.argsort(-score)[: max(r99.TOP, int(np.ceil(r99.TOP * n / 10_000)))])
        sc = r114.programme_at(c=c, widx=widx, k=k, form=form, offs=top, excl=-1)
        j = int(np.argmax(sc))
        if sc[j] > best[0]:
            best = (float(sc[j]), f"{form} offset {int(top[j])}")
    return best


def _work(item: tuple[str, str, list[tuple]]) -> list[tuple]:
    language, name, texts = item
    r109.use(language=language)
    k = r96.streams()[name]
    rows = []
    for i, copy, c, widx in texts:
        if len(k) > len(c) + r99.TOP:
            sc, desc = search(c=c, widx=widx, k=k, pre=PREFILTER[language])
            rows.append((name, i, copy, sc, desc))
    return rows


def _control(item: tuple) -> tuple[float, str]:
    language, seed, start, kname, off, form, woff, wname = item
    r109.use(language=language)
    c, widx = r111.planted(language=language, start=start, kname=kname, off=off, form=form, woff=woff, wname=wname)
    sc, desc = search(c=c, widx=widx, k=r96.streams()[kname], pre=PREFILTER[language])
    return sc, f"control {seed}: held-out word {start}, {kname} {form} offset {off} → {desc}"


def main() -> None:
    """Run the controls, then the text-stream search on whole segments under the chosen word model."""
    language = os.environ["WORD_MODEL_LANGUAGE"]
    rng = np.random.default_rng(3301)
    segs, ks = lp.segments(), r96.streams()
    texts, diffs = [], {}
    for i in lp.UNSOLVED:
        c, widx = r100.whole(words=segs[i][0])
        if len(c) >= r91.HEAD:
            diffs[i] = len(c) - len(segs[i][0])
            texts.append((i, -1, c, widx))
            texts += [(i, j, np.array(dshuffle(c=c, rng=rng), dtype=np.int64), widx) for j in range(COPIES)]
    held, wnames = r109.split(language=language)[1], list(r95.streams())
    fit = [s for s in ks if len(ks[s]) > 2_000]
    plan = []
    for s in range(r95.CONTROLS):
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
    print(f"python {sys.version.split()[0]}; {language}; streams {len(ks)}; segments {diffs}", flush=True)
    with ProcessPoolExecutor(max_workers=12) as pool:
        cf = [pool.submit(_control, p) for p in plan]
        # long streams go one text at a time so their searches spread over the workers (from #115)
        jobs = [(language, n, [t]) for n in ks if len(ks[n]) > SPLIT for t in texts]
        jobs += [(language, n, texts) for n in ks if len(ks[n]) <= SPLIT]
        wf = [pool.submit(_work, job) for job in jobs]
        ctrl, rows = [f.result() for f in cf], [r for f in wf for r in f.result()]
    table = OUT / f"r112_stream_maxima_{language}_{date.today()}.tsv"
    table.write_text("".join(f"{n}\t{i}\t{j}\t{sc:.6f}\t{d}\n" for n, i, j, sc, d in rows))
    maxima = {i: np.array([max(r[3] for r in rows if r[1] == i and r[2] == j) for j in range(COPIES)]) for i in diffs}
    lines = r104.pooled_lines(maxima=maxima, diffs=diffs, q=1 - ALPHA / len(diffs))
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
    print(f"{language} texts on whole segments: searches {len(rows)}; real hits {hits} of {len(diffs)} segments")
    for r in sorted((r for r in rows if r[2] == -1), key=lambda r: r[3], reverse=True)[:6]:
        print(f"   {r[3]:.3f} {r[0]} | segment {r[1]} {r[4]}")


if __name__ == "__main__":
    main()
