"""Round #530: #520's word-length exclusion on the parked corpora (higher-register English, a lipogram, Hermetic and
Old Norse texts, Sanskrit), each fitted with #520's chain; LP2 is excluded when its z against held-out blocks falls
under the bar. The best fit gets #109's stream search. Stages: screen, real.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.language_word_lengths.parked_corpora_exclusion
"""

import os
import re
from statistics import NormalDist

from liber_primus.bounds.additive_keys.rarest_step_bound import words
from liber_primus.core import gematria as lp
from liber_primus.statistics.language_word_lengths import language_length_atlas as r520
from liber_primus.statistics.shared_machinery import page_alignment_battery as b

WS = lp.RAW / "wikisource"
GUT = {
    "Gadsby (lipogram)": "pg47342.txt",
    "Dee, Mathematicall Praeface": "pg22062.txt",
    "Euclid, Casey's six books": "pg21076.txt",
    "Kybalion (Hermetic)": "pg14209.txt",
    "Poetic Edda, Bellows (English)": "pg73533.txt",
}
WIKI = {
    "Agrippa, Occult Philosophy": ("agrippa_occult_philosophy.txt",),
    "Divine Pymander (Hermetica)": ("divine_pymander.txt",),
    "Old Norse (Voluspa, Havamal, Gylfaginning)": ("voluspa.txt", "havamal.txt", "gylfaginning.txt"),
    "Sanskrit (Bhagavad Gita)": ("bhagavadgita_sa.txt",),
}
VOWEL = dict(
    zip("अआइईउऊऋॠऌएऐओऔ", ["a", "aa", "i", "ii", "u", "uu", "ri", "rii", "li", "e", "ai", "o", "au"], strict=True)
)
SIGN = dict(zip("ािीुूृॄॢेैोौ", ["aa", "i", "ii", "u", "uu", "ri", "rii", "li", "e", "ai", "o", "au"], strict=True))
CONS = dict(
    zip(
        "कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहळ",
        [
            "k",
            "kh",
            "g",
            "gh",
            "n",
            "c",
            "ch",
            "j",
            "jh",
            "n",
            "t",
            "th",
            "d",
            "dh",
            "n",
            "t",
            "th",
            "d",
            "dh",
            "n",
            "p",
            "ph",
            "b",
            "bh",
            "m",
            "y",
            "r",
            "l",
            "v",
            "sh",
            "sh",
            "s",
            "h",
            "l",
        ],
        strict=True,
    )
)
VIRAMA, MARKS = "्", {"ं": "m", "ः": "h", "ँ": "m"}  # noqa: RUF001 - Devanagari marks


def devanagari(text: str) -> str:
    """Transliterate Devanagari to plain Latin letters; a consonant carries a unless a vowel sign or virama follows."""
    out = []
    for i, ch in enumerate(text):
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if ch in CONS:
            out.append(CONS[ch] + ("" if nxt in SIGN or nxt == VIRAMA else "a"))
        else:
            out.append(VOWEL.get(ch) or SIGN.get(ch) or MARKS.get(ch) or ("" if ch == VIRAMA else ch))
    return "".join(out)


def gut(name: str) -> list[int]:
    """Return the word lengths of a Gutenberg text in runes."""
    t = (r520.GUT / name).read_text(encoding="utf-8")
    t = t[t.index("*** START") : t.index("*** END")]
    return [len(w) for w in words(re.sub(r"\[[^\]]*\]", " ", t.split("\n", 1)[1])) if w]


def wiki(files: tuple[str, ...]) -> list[int]:
    """Return the word lengths of Wikisource files in runes."""
    t = " ".join((WS / f).read_text(encoding="utf-8") for f in files)
    t = re.sub(r"\[[^\]]*\]|\d+", " ", devanagari(t))
    return [len(w) for w in words(t) if w]


def texts() -> dict[str, list[int]]:
    """The parked texts that hold two LP2-sized halves; shorter ones are reported and left out."""
    raw = {k: gut(v) for k, v in GUT.items()} | {k: wiki(v) for k, v in WIKI.items()}
    need = 2 * len(r520.lp2()) + r520.STEP
    for k, v in raw.items():
        print(f"{k}: {len(v)} words{'' if len(v) >= need else f', under {need}: left out'}", flush=True)
    return {k: v for k, v in raw.items() if len(v) >= need}


def bar(models: int) -> float:
    """Return the exclusion z bar for a given number of models."""
    return -NormalDist().inv_cdf(0.005 / models)


def stage_screen() -> None:
    """Check sizes, controls and power of the parked corpora."""
    new = texts()
    level = bar(len(new))
    print(f"models {len(new)}, bar z below -{level:.2f}")
    _, held = r520.models()
    for name, c in (("solved pages", r520.solved()), ("novel block", r520.classes(r520._novel()))):
        z = r520.exclusion(c, texts=new)
        print(f"control, {name}: excluded {[k for k, v in z.items() if v < -level]}; all z {z}", flush=True)
    size, eng = len(r520.lp2()), held["eng-kjv"]
    block = r520.classes(eng[len(eng) // 2 : len(eng) // 2 + size])
    z = r520.exclusion(block, texts=new)
    print(f"power: a {size}-word King James block is excluded by {[k for k, v in z.items() if v < -level]}; z {z}")
    for k, v in new.items():
        hits = sum(
            r520.exclusion(r520.classes(held[o][len(held[o]) // 2 : len(held[o]) // 2 + size]), texts={k: v})[k]
            < -level
            for o in r520.LANGS
        )
        print(f"power, {k}: excludes {hits} of {len(r520.LANGS)} New Testament blocks", flush=True)


def stage_real() -> None:
    """Exclude LP2 from each parked corpus and search the best fit."""
    b.rules_clean("530")
    new = texts()
    level = bar(len(new))
    z = r520.exclusion(r520.lp2(), texts=new)
    fits = [k for k, v in z.items() if v >= -level]
    print(f"LP2 exclusion at z below -{level:.2f}: {[k for k, v in z.items() if v < -level]}")
    print(f"fits: {fits}; all z {z}", flush=True)


def main() -> None:
    """Run the STAGE env stage: screen or real."""
    {"screen": stage_screen, "real": stage_real}[os.environ["STAGE"]]()


if __name__ == "__main__":
    main()
