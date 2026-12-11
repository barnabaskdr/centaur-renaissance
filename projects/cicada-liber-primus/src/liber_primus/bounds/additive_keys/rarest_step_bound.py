"""Roadmap #006.6: the rarest-step bound under other plaintexts. An additive key gives a doublet rate no lower than the
plaintext's rarest difference share; a share below the pages' 0.0066 reopens the additive families. Tests Latin
(Gutenberg 218), Old English (9701) and solved English after Atbash, reversal and prime-value reordering.
Usage: lab.py run cicada-liber-primus liber_primus.bounds.additive_keys.rarest_step_bound
"""

import itertools
import re
import unicodedata
from collections import Counter

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp

GUT = lp.RAW / "gutenberg"
OBSERVED = 0.0066
OE_LETTERS = {"Þ": "TH", "Ð": "TH", "Æ": "AE", "Ƿ": "W"}


def body(name: str) -> str:
    """Return the Gutenberg text of a file between its START and END markers."""
    text = (GUT / name).read_text(encoding="utf-8")
    return text[text.index("*** START") : text.index("*** END")]


def words(text: str) -> list[list[int]]:
    """Return rune words; Old English letters go to their Gematria Primus runes and accents are dropped."""
    text = text.upper()
    for a, b in OE_LETTERS.items():
        text = text.replace(a, b)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return [runes(w) for w in re.findall(r"[A-Z]+", text)]


def latin_text() -> list[list[int]]:
    """Return Caesar (Gutenberg 218) as rune words, dropping bracketed editorial passages."""
    t = body("pg218.txt")
    t = t[t.index("GALLIA est") :]
    return words(re.sub(r"\[[^\]]*\]", " ", t))  # editors' bracketed passages are suspected interpolations


def old_english() -> list[list[int]]:
    """Return the Beowulf text (Gutenberg 9701) as rune words, dropping glossary and non-text lines."""
    t = body("pg9701.txt")
    t = t[t.index("Hwæt! wē Gār-Dena") : t.index("LIST OF NAMES; NOTES; AND GLOSSARY.")]
    return words("\n".join(ln for ln in t.splitlines() if not re.fullmatch(r"[^a-zæþðā-ž]*", ln)))


def english() -> list[list[int]]:
    """Return Pride and Prejudice (Gutenberg 1342) as rune words."""
    t = body("pg1342.txt")
    return words(t[t.index("\n") :])


def shares(stream: list[int]) -> np.ndarray:
    """Return the normalised distribution of lag-1 differences mod 29 for a rune stream."""
    c = Counter((b - a) % lp.N for a, b in itertools.pairwise(stream))
    d = np.array([c[k] for k in range(lp.N)], dtype=float)
    return d / d.sum()


def report(name: str, *, stream: list[int]) -> None:
    """Print a stream length, doublet share and rarest step, and whether it reopens the additive families."""
    d = shares(stream)
    k = int(d.argmin())
    verdict = "REOPENS the additive families" if d.min() < OBSERVED else "additive families stay closed"
    print(
        f"{name:44s} {len(stream):7d} runes  doublet share {d[0]:.4f}  rarest step d={k:2d} {d.min():.4f} → {verdict}"
    )


def main() -> None:
    """Report the rarest-step bound for each plaintext source and each solved-English transform."""
    solved = [r for ws in lp.plain_segments() for w in ws for r in w]
    order = sorted(range(lp.N), key=lambda i: (lp.primes(lp.N)[i] % lp.N, i))
    reorder = {r: order.index(r) for r in range(lp.N)}
    print(f"observed unsolved doublet rate {OBSERVED}; bound = min over d of the plaintext difference share")
    report(name="solved Liber Primus English", stream=solved)
    report(name="solved English, Atbash (p → 28 - p)", stream=[lp.N - 1 - r for r in solved])
    report(name="solved English, reversed", stream=solved[::-1])
    report(name="solved English, prime-value reordering", stream=[reorder[r] for r in solved])
    for name, ws in (
        ("English, Pride and Prejudice (Gutenberg 1342)", english()),
        ("Latin, De Bello Gallico I-IV (Gutenberg 218)", latin_text()),
        ("Old English, Beowulf (Gutenberg 9701)", old_english()),
    ):
        report(name=name, stream=[r for w in ws for r in w])
    print(f"prime-value reordering (rune index → new index): {[reorder[r] for r in range(lp.N)]}")


if __name__ == "__main__":
    main()
