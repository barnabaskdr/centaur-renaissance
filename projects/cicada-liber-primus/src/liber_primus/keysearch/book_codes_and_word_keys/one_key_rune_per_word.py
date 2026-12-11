"""Round #387: one key rune per word of an outside text, the word's index or prime-value sum mod 29. Each book's
predicted ciphertext IoC comes first; forms outside the uniform-key band drop, and the rest go through #264's
search.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_codes_and_word_keys.one_key_rune_per_word
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.alphabet_and_transposition.retranscribed_texts import spell
from liber_primus.keysearch.book_running_keys.macos_word_list import HELD, search
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import PLAIN

LOW, HIGH, N, WINDOWS, MIN_WORDS = 0.9989, 1.0013, 12_956, 40, 1000
PV = np.array(lp.primes(lp.N))
PLAIN_RUNES = np.array([r for s in PLAIN for r in s])
SHARE = np.bincount(PLAIN_RUNES, minlength=lp.N) / len(PLAIN_RUNES)


def books() -> dict[str, str]:
    """Return the text of each held book, keyed by file name."""
    paths = [*k1.KT.glob("*.txt"), *(k1.KT / "sacred").rglob("*.txt"), *(lp.RAW / "gutenberg").glob("*.txt")]
    return {p.stem: p.read_text(encoding="utf-8", errors="ignore") for p in sorted(paths)}


def forms(text: str) -> dict[str, np.ndarray]:
    """Return the per-word index-sum and prime-sum key streams of a text in both spellings."""
    out = {}
    for spelling in ("cw", "thng"):
        ws = spell(text, spelling=spelling)
        out[f"{spelling} index"] = np.array([sum(w) % lp.N for w in ws])
        out[f"{spelling} prime"] = np.array([int(PV[w].sum()) % lp.N for w in ws])
    return out


def predicted(k: np.ndarray, *, rng: np.random.Generator) -> float:
    """Mean IoC × 29 of solved-share plaintext under windows of the key, a short key cycling."""
    vals = []
    for _ in range(WINDOWS):
        run = np.roll(k, -int(rng.integers(0, len(k))))
        run = np.resize(run, N)
        c = (rng.choice(lp.N, N, p=SHARE) + run) % lp.N
        n = np.bincount(c, minlength=lp.N)
        vals.append(29 * float((n * (n - 1)).sum()) / (N * (N - 1)))
    return float(np.mean(vals))


def _work(item: tuple) -> tuple:
    name, i, c, cn, k = item
    real, null = search(c, k, d2.MODEL), search(cn, k, d2.MODEL)
    return real[0], null[0], name, i, real[1]


def main() -> None:
    """Compare predicted IoCs with the uniform band, then search the surviving forms."""
    rng = np.random.default_rng(387)
    print(f"python {sys.version.split()[0]}; solved runes {len(PLAIN_RUNES)}", flush=True)
    uniform = predicted(rng.integers(0, lp.N, 2 * N), rng=rng)
    runs = []
    k = forms(books()["geb"])["cw index"]
    for _ in range(10):
        s, off = int(rng.integers(0, len(PLAIN[3]) - 200)), int(rng.integers(0, len(k) - 300))
        plant = k1.encipher(plain=PLAIN[3][s : s + 200], k=k, off=off)
        runs.append(search(plant, k, HELD)[0])
    print(f"controls uniform key {uniform:.4f}; plants {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    kept, table = {}, []
    for title, text in books().items():
        for form, k in forms(text).items():
            if len(k) < MIN_WORDS:
                continue
            ioc = predicted(k, rng=rng)
            table.append((ioc, title, form, len(k)))
            if LOW <= ioc <= HIGH:
                kept[f"{title} {form}"] = k
    table.sort()
    print(f"forms {len(table)}; kept {len(kept)}; IoC {table[0][0]:.4f} to {table[-1][0]:.4f}", flush=True)
    for ioc, title, form, n in table[:12]:
        print(f"   {ioc:.4f} {title} {form} ({n} words)", flush=True)
    items = [(name, i, c, cn, k) for name, k in kept.items() for i, c, cn in d2.CIPHERS]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(_work, items))
    if rows:
        k1.report(label=f"#387 word keys ({len(kept)} forms)", rows=rows, ctrl=max(runs))


if __name__ == "__main__":
    main()
