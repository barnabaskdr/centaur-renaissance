"""Round #482: the named streams searched under trigram models trained on Esperanto, Lojban and Toki Pona, whose heads
the solved model reads badly. A model's own line is the tenth percentile of its plants, since each language has its
own entropy. Each corpus is cut 80/20: model on the first part, plants from the rest.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.language_models.constructed_language_models
"""

import os
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import SIZE, search
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys
from liber_primus.statistics.word_shape_texts.constructed_languages import GUT, TATOEBA, clean, gutenberg, tatoeba
from liber_primus.statistics.word_shape_texts.early_modern_spelling import spelt

CORPUS = {
    "Esperanto": lambda: gutenberg(*GUT["Esperanto, Gutenberg"]),
    "Lojban": lambda: tatoeba(TATOEBA["Lojban, Tatoeba"]),
    "Toki Pona": lambda: tatoeba(TATOEBA["Toki Pona, Tatoeba"]),
}
PLANTS = 30


@cache
def language(name: str) -> tuple[lp.NGram, list[int]]:
    """Return the trigram model on the first 80% of a corpus and the rest as held-out runes."""
    rs = spelt(clean(CORPUS[name]()))[2]
    cut = len(rs) * 4 // 5
    return lp.NGram([[r for w in rs[:cut] for r in w]]), [r for w in rs[cut:] for r in w]


@cache
def streams() -> dict[str, np.ndarray]:
    """Return the named and rune text key streams of the full size."""
    out = {n: np.array(k, dtype=np.int64) for n, k in keys().items()}
    out |= {n.removesuffix(" :: rune"): k[:SIZE] for n, k in k1.text_streams().items() if n.endswith(" :: rune")}
    return {n: k for n, k in out.items() if "reversed" not in n and len(k) >= SIZE}


def _control(item: tuple) -> float:
    lang, c, name = item
    return max(v[0] for v in search(c, {name: streams()[name]}, language(lang)[0]).values())


def _work(item: tuple) -> list[tuple]:
    lang, i, c, cn = item
    model = language(lang)[0]
    real, null = search(c, streams(), model), search(cn, streams(), model)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Fit each language, plant its own line, then search every stream on the heads and copies."""
    rng = np.random.default_rng(482)
    ks, jobs = streams(), []
    print(f"streams {len(ks)}", flush=True)
    for lang in CORPUS:
        held = language(lang)[1]
        for _ in range(PLANTS):
            name, off = list(ks)[int(rng.integers(len(ks)))], int(rng.integers(4000))
            t = int(rng.integers(0, len(held) - d2.HEAD))
            jobs.append((lang, k1.encipher(plain=held[t : t + d2.HEAD], k=ks[name][off:], off=0), name))
    lines = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        runs = list(pool.map(_control, jobs))
        for n, lang in enumerate(CORPUS):
            part = sorted(runs[n * PLANTS : (n + 1) * PLANTS])
            lines[lang] = float(np.quantile(part, 0.1))
            print(f"{lang}: line {lines[lang]:.3f}; plants {[round(r, 3) for r in part]}", flush=True)
        if os.environ.get("CONTROLS_ONLY"):
            return
        for lang in CORPUS:
            rows = [r for p in pool.map(_work, [(lang, i, c, cn) for i, c, cn in d2.CIPHERS]) for r in p]
            real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
            hits = int(((real >= lines[lang]) & (real > null.max())).sum())
            print(
                f"#482 {lang} ({len(rows)} searches): real max {real.max():.3f}, null max {null.max():.3f}; hits {hits}"
            )
            for r in sorted(rows, key=lambda r: -r[0])[:4]:
                print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[2]} | segment {r[3]} {r[4]}", flush=True)


if __name__ == "__main__":
    main()
