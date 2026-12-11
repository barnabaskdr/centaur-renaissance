"""Roadmap #085: Latin and Old English plaintexts. Trigram scorers on 80% of Caesar and Beowulf, each with a hit line
midway between its held-out windows and their rune shuffles, rerun #080.2's named streams with interrupters and
#084.2's within-word orders on every unsolved head. Trials clause per language; two controls per language.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.language_models.latin_old_english_trigrams
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import gematria as lp
from liber_primus.keysearch.named_numeric_streams import plain_numeric_streams as r80
from liber_primus.keysearch.named_numeric_streams import xor_composition_orders as r84

HEAD = 200
WINDOWS = 200
LANGS = {"English": e6.english, "Latin": e6.latin_text, "Old English": e6.old_english}


@cache
def split(lang: str) -> tuple[list[list[int]], list[list[int]]]:
    """Return the first 80% and the rest of a language text as word lists."""
    ws = [w for w in LANGS[lang]() if w]
    cut = int(0.8 * len(ws))
    return ws[:cut], ws[cut:]


@cache
def model(lang: str) -> lp.NGram:
    """Return the trigram model trained on the first 80% of a language text."""
    return lp.NGram([[r for w in split(lang=lang)[0] for r in w]])


def calibrate(lang: str, *, rng) -> tuple[float, bool]:
    """Return the language's hit line and whether every held-out window beats every shuffled one."""
    flat = np.array([r for w in split(lang=lang)[1] for r in w])
    starts = rng.integers(0, len(flat) - HEAD, WINDOWS)
    real = model(lang=lang).score_batch(np.array([flat[s : s + HEAD] for s in starts]))
    shuf = model(lang=lang).score_batch(np.array([rng.permutation(flat[s : s + HEAD]) for s in starts]))
    line = (real.mean() + shuf.mean()) / 2
    sep = bool(real.min() > shuf.max())
    print(
        f"{lang}: held-out {real.mean():.3f} (min {real.min():.3f}), shuffled {shuf.mean():.3f} "
        f"(max {shuf.max():.3f}); line {line:.3f}; separates {sep}",
        flush=True,
    )
    return float(line), sep


def controls(lang: str, line: float) -> None:
    """Run the planted controls for a language against its hit line."""
    m, k = model(lang=lang), r84.streams()["phi(primes)"]
    ws = r84.head_words(ws=split(lang=lang)[1][100:])
    p = [r for w in ws for r in w]
    out, j = [], 1234
    for r in p:
        if r == lp.F:
            out.append(r)
            continue
        out.append(int((r + k[j]) % lp.N))
        j += 1
    sc, _ = r80.search(c=out, k=k, model=m)
    print(f"   control streams: {sc:.3f}; reaches line {sc >= line}")
    flat = np.array(p)
    fwd = r84.order_index(lens=[len(w) for w in ws], order="reversed")
    c = (flat[fwd] + k[1234 + fwd]) % lp.N
    cw, s = [], 0
    for w in ws:
        cw.append([int(x) for x in c[s : s + len(w)]])
        s += len(w)
    sc, _ = r84.order_search(ws=cw, k=k, model=m)
    print(f"   control word order: {sc:.3f}; reaches line {sc >= line}", flush=True)


def _work(item: tuple[str, str, int, list[list[int]], list[list[int]]]) -> list[tuple]:
    lang, name, i, ws, wn = item
    m, k = model(lang=lang), r84.streams()[name]
    c, cn = [r for w in ws for r in w], [r for w in wn for r in w]
    real, null = r80.search(c=c, k=k, model=m), r80.search(c=cn, k=k, model=m)
    rows = [(real[0], null[0], real[1], lang, f"{name} :: streams", i)]
    real, null = r84.order_search(ws=ws, k=k, model=m), r84.order_search(ws=wn, k=k, model=m)
    return [*rows, (real[0], null[0], real[1], lang, f"{name} :: word order", i)]


def main() -> None:
    """Calibrate each language, then rerun the named streams and word orders on every head."""
    rng = np.random.default_rng(3301)
    segs = lp.segments()
    print(f"python {sys.version.split()[0]}; windows {WINDOWS} of {HEAD} runes; training share 0.8")
    lines = {}
    for lang in LANGS:
        line, sep = calibrate(lang=lang, rng=rng)
        if lang != "English" and sep:
            lines[lang] = line
            controls(lang=lang, line=line)
    heads = []
    for i in lp.UNSOLVED:
        if sum(map(len, segs[i][0])) >= HEAD:
            ws = r84.head_words(ws=[w for w in segs[i][0] if w])
            heads.append((i, ws, r84._null_words(ws=ws, rng=rng)))
    items = [(lang, name, i, ws, wn) for lang in lines for name in r84.streams() for i, ws, wn in heads]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(_work, items) for r in rs]
    for lang, line in lines.items():
        sub = [r for r in rows if r[3] == lang]
        real, null = np.array([r[0] for r in sub]), np.array([r[1] for r in sub])
        print(
            f"#085 {lang}: searches {len(sub)}; line {line:.3f}; real max {real.max():.3f}, null max {null.max():.3f}; "
            f"real hits {int((real >= line).sum())}, null hits {int((null >= line).sum())}; "
            f"trials clause (real max > null max): {real.max() > null.max()}"
        )
        for r in sorted(sub, reverse=True)[:4]:
            print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[4]} | segment {r[5]} {r[2]}")


if __name__ == "__main__":
    main()
