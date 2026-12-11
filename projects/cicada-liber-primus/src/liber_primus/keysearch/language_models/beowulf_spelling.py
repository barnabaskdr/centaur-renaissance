"""Round #196: #147's family test for the named primes and phi(primes) under Old English (Beowulf) windows written in
runes three ways: #147's, with the Old English letters split, and letter by letter with no digraph runes.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.language_models.beowulf_spelling
"""

import re
import sys
import unicodedata

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.bounds.additive_keys.marker_rune import SINGLE, runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.key_family_tests import familywise_enciphered_f as r145
from liber_primus.keysearch.key_family_tests import key_family_fingerprint as r144

FAMILIES = ("named primes", "named phi(primes)", "uniform random")
SPLIT = {"Þ": "TH", "Ð": "TH", "Æ": "AE", "Ƿ": "W"}


def _passage() -> str:
    t = e6.body("pg9701.txt")
    t = t[t.index("Hwæt! wē Gār-Dena") : t.index("LIST OF NAMES; NOTES; AND GLOSSARY.")]
    return "\n".join(ln for ln in t.splitlines() if not re.fullmatch(r"[^a-zæþðā-ž]*", ln))


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def _letters(word: str) -> list[int]:
    return [lp.LATIN.index(SINGLE.get(ch, ch)) for ch in word]


def split_letters() -> list[list[int]]:
    """Return Beowulf's rune words with Þ, Ð and Æ split into two runes and Gematria Primus digraphs otherwise."""
    out = []
    for w in re.findall(r"[A-ZÞÐÆǷ]+", _ascii_keep(_passage().upper())):
        word: list[int] = []
        for part in re.split(r"([ÞÐÆǷ])", w):
            word += _letters(SPLIT[part]) if part in SPLIT else runes(part)
        out.append(word)
    return out


def letter_by_letter() -> list[list[int]]:
    """Return Beowulf's rune words with every Latin letter as its own rune."""
    text = _passage().upper()
    for a, b in SPLIT.items():
        text = text.replace(a, b)
    return [_letters(w) for w in re.findall(r"[A-Z]+", _ascii(text))]


def _ascii_keep(text: str) -> str:
    return "".join(ch if ch in SPLIT else _ascii(ch) for ch in text)


def main() -> None:
    """Run the family test for each Old English transliteration and print each verdict."""
    r144.LANGUAGES |= {"split letters": split_letters, "letter by letter": letter_by_letter}
    langs = ("old english", "split letters", "letter by letter")
    print(f"python {sys.version.split()[0]}; transliterations {langs}; families {FAMILIES}", flush=True)
    for lang in langs:
        words = r144.LANGUAGES[lang]()
        print(f"{lang}: {sum(map(len, words))} runes in {len(words)} words", flush=True)
        rows: dict[str, list[list[str]]] = {}
        for seed in r145.SEEDS:
            for name in FAMILIES:
                for shifted in (False, True):
                    _, _, _q, _, bad, _ = r144.family((name, shifted, False, 400, seed, 0.25, "", lang, ""))
                    rows.setdefault(f"{name}{' + word shift' if shifted else ''}", []).append(bad)
        ok = all(not any(per) for t, per in rows.items() if t.startswith("uniform random"))
        print(f"{lang}: reference admitted in every seed: {ok}")
        for tag, per in rows.items():
            print(f"   {tag:40s} {r145._verdict(per):9s} {per}", flush=True)


if __name__ == "__main__":
    main()
