"""Roadmap #086: #082's compositions and multiplication, and #008.2's streams of the 13 texts in #077's tiers 1 and 2
on the unsolved heads and mid windows, both under #085's Latin and Old English scorers and hit lines. Trials clause
per language and part; held-out controls in each language.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.language_models.composed_streams_texts
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.book_codes_and_word_keys import tiered_book_codes as r77
from liber_primus.keysearch.book_running_keys import mid_window_streams as r72
from liber_primus.keysearch.language_models import latin_old_english_trigrams as r85
from liber_primus.keysearch.named_numeric_streams import reopened_numeric_families as r82
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

LANGS = ("Latin", "Old English")
HEAD = 200


def held_window(lang: str) -> np.ndarray:
    """Return a held-out window of the language model text as rune indices."""
    return np.array([r for w in r85.split(lang=lang)[1][100:] for r in w][:HEAD])


def _compose(item: tuple[str, str, int, list[int], list[int]]) -> list[tuple]:
    lang, name, i, c, cn = item
    m, k = r85.model(lang=lang), r82.streams()[name]
    rows = []
    for family in ("compose x=p", "compose x=c", "multiply"):
        real, desc = r82.search(c=c, k=k, family=family, model=m)
        null, _ = r82.search(c=cn, k=k, family=family, model=m)
        rows.append((real, null, desc, lang, f"{name} :: {family}", i))
    return rows


def _stream(item: tuple[str, str, np.ndarray]) -> list[tuple]:
    lang, name, k = item
    m = r85.model(lang=lang)
    rows = []
    for i, c, cn in [*d2.CIPHERS, *r72.WINDOWS]:
        real, desc = e4.search(c=c, k=k, model=m)
        null, _ = e4.search(c=cn, k=k, model=m)
        rows.append((real, null, desc, lang, name, i))
    return rows


def controls(lang: str, line: float, liber_al: np.ndarray) -> None:
    """Run the held-out composition and multiplication controls for a language."""
    m, p, ks = r85.model(lang=lang), held_window(lang=lang), r82.streams()
    prime = r82.GT[r82.GN.index("prime")]
    c = (p + ks["phi(primes)"][1234 : 1234 + HEAD] + np.concatenate([[0], prime[p[:-1]]])) % lp.N
    sc, _ = r82.search(c=list(c), k=ks["phi(primes)"], family="compose x=p", model=m)
    print(f"   control composition: {sc:.3f}; reaches line {sc >= line}")
    k = ks["primes"][ks["primes"] != 0]
    sc, _ = r82.search(c=list(p * k[77 : 77 + HEAD] % lp.N), k=ks["primes"], family="multiply", model=m)
    print(f"   control multiplication: {sc:.3f}; reaches line {sc >= line}")
    out, j = [], 1234
    for pr in p:
        c = (pr + liber_al[j]) % lp.N
        j += 1
        if out and c == out[-1] and avoid.RNG.random() < 0.81:
            c = (pr + liber_al[j]) % lp.N
            j += 1
        out.append(int(c))
    sc, _ = e4.search(c=out, k=liber_al, model=m)
    print(f"   control stream (Liber AL runes, skips): {sc:.3f}; reaches line {sc >= line}", flush=True)


def report(label: str, *, rows: list[tuple], line: float) -> None:
    """Print the searches, line, maxima, hits and trials clause of a result set."""
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(
        f"#086 {label}: searches {len(rows)}; line {line:.3f}; real max {real.max():.3f}, null max {null.max():.3f}; "
        f"real hits {int((real >= line).sum())}, null hits {int((null >= line).sum())}; "
        f"trials clause (real max > null max): {real.max() > null.max()}"
    )
    for r in sorted(rows, reverse=True)[:3]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[4]} | segment {r[5]} {r[2]}")


def main() -> None:
    """Run the controls, then the compositions and streams of the tier texts for each language."""
    rng = np.random.default_rng(3301)
    segs = lp.segments()
    print(f"python {sys.version.split()[0]}; languages {LANGS}")
    lines = {lang: r85.calibrate(lang=lang, rng=rng)[0] for lang in r85.LANGS}
    one, two, _ = r77.tiers()
    texts = {**one, **two}
    streams = {}
    for name, ws in texts.items():
        for direction, w in (("", ws), (" reversed", [x[::-1] for x in ws[::-1]])):
            for t, k in k1.transforms(ws=w).items():
                streams[f"{name}{direction} :: {t}"] = k.astype(np.int64)
    print(f"tier 1 and 2 texts {len(texts)}; streams {len(streams)}; windows {len(d2.CIPHERS) + len(r72.WINDOWS)}")
    for lang in LANGS:
        print(f"{lang} controls (line {lines[lang]:.3f}):")
        controls(lang=lang, line=lines[lang], liber_al=streams["Crowley, Liber AL :: rune"])
    heads = []
    for i in lp.UNSOLVED:
        c = [r for w in segs[i][0] for r in w][:HEAD]
        if len(c) == HEAD:
            heads.append((i, c, e4.dshuffle(c=np.array(c), rng=rng)))
    compose = [(lang, name, i, c, cn) for lang in LANGS for name in r82.streams() for i, c, cn in heads]
    stream = [(lang, name, k) for lang in LANGS for name, k in streams.items()]
    with ProcessPoolExecutor(max_workers=12) as pool:
        crows = [r for rs in pool.map(_compose, compose) for r in rs]
        srows = [r for rs in pool.map(_stream, stream) for r in rs]
    for lang in LANGS:
        report(label=f"{lang} compositions", rows=[r for r in crows if r[3] == lang], line=lines[lang])
        report(label=f"{lang} tier 1–2 streams", rows=[r for r in srows if r[3] == lang], line=lines[lang])


if __name__ == "__main__":
    main()
