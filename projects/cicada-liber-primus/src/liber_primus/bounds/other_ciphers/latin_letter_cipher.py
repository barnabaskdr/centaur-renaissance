"""Roadmap #015.14: a tool that enciphers Latin letters (26-letter Vigenère, word breaks kept) and only then writes the
result in Gematria Primus runes by the English digraph rules. Fingerprinted on 200 Pride and Prejudice windows in
the unsolved pages' layout, under the solved pages' keys and a random key.
Usage: lab.py run cicada-liber-primus liber_primus.bounds.other_ciphers.latin_letter_cipher
"""

import re

import numpy as np

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.bounds.other_ciphers import alberti_disk as la
from liber_primus.bounds.other_ciphers import alternative_groups as n1

A = ord("A")
KEYS = {"DIVINITY": "DIVINITY", "CIRCUMFERENCE": "CIRCUMFERENCE", "FIRFUMFERENFE": "FIRFUMFERENFE", "random": None}


def letter_words() -> list[str]:
    """Return the Pride and Prejudice text as upper-case Latin letter words."""
    return re.findall(r"[A-Z]+", e6.body("pg1342.txt").upper())


def encipher(words: list[str], *, key: str | None, rng: np.random.Generator) -> list[list[int]]:
    """Vigenère-encipher Latin letter words with a key or random shifts and write them as runes."""
    j, out = 0, []
    for w in words:
        ks = rng.integers(26, size=len(w)) if key is None else [ord(key[(j + i) % len(key)]) - A for i in range(len(w))]
        j += len(w)
        out.append(runes("".join(chr(A + (ord(ch) - A + int(k)) % 26) for ch, k in zip(w, ks, strict=True))))
    return out


def main() -> None:
    """Fingerprint the Latin-letter cipher under each key and report which keys survive."""
    words = letter_words()
    n = len(la.T.c)
    obs = n1.fp(c=la.T.c, ws=la.T.starts["word"])
    rng = np.random.default_rng(3301)
    for name, key in KEYS.items():
        fps = []
        for o in rng.integers(0, len(words) - 4 * n // 3, size=200):
            rw = encipher(words=words[o : o + n], key=key, rng=rng)
            c = np.array([r for w in rw for r in w])[:n]
            ws = np.zeros(len(c), bool)
            ws[np.cumsum([0] + [len(w) for w in rw])[:-1][np.cumsum([0] + [len(w) for w in rw])[:-1] < n]] = True
            fps.append(n1.fp(c=c, ws=ws))
        bad = [
            k
            for k in obs
            if k != "pairs"
            and not np.percentile([f[k] for f in fps], 2.5) <= obs[k] <= np.percentile([f[k] for f in fps], 97.5)
        ]
        share = np.mean([f["doublet share"] for f in fps])
        print(f"T14 {name}: doublet share {share:.4f} against {obs['doublet share']:.4f}; fails {bad or 'nothing'}")


if __name__ == "__main__":
    main()
