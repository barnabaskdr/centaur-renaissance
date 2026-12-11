"""Round #598: a phonemic English plaintext. The solved plaintext, Burton and #400's five prose texts are transcribed
through CMUdict to runes, one per phoneme or two for diphthongs, affricates, SH, ZH and ER, against the unsolved
word shape with #478's power.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_shape_texts.phonemic_plaintext
"""

import itertools
import re
import sys

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.statistics.sentence_periods.unit_start_word_length import MARKS, TEXTS, rune_units
from liber_primus.statistics.word_insertion_nulls.fused_function_words import shape
from liber_primus.statistics.word_shape_texts.early_modern_spelling import power
from liber_primus.statistics.word_shape_texts.equal_sum_word_swap import PROSE, interval, tokens

CMU = lp.RAW / "cmudict" / "cmudict.dict"
ONE = dict(
    AA="A", AE="AE", AH="U", AO="O", AW="A", AY="I", B="B", CH="C", D="D", DH="TH", EH="E", ER="R", EY="E", F="F",
    G="G", HH="H", IH="I", IY="I", JH="J", K="C", L="L", M="M", N="N", NG="NG", OW="O", OY="OE", P="P", R="R", S="S",
    SH="S", T="T", TH="TH", UH="U", UW="U", V="F", W="W", Y="Y", Z="S", ZH="S",
)  # fmt: skip
TWO = {**ONE, "AW": "A U", "AY": "A I", "EY": "E I", "OW": "O U", "OY": "O I", "CH": "T S", "JH": "D S",
       "SH": "S H", "ZH": "S H", "ER": "E R"}  # fmt: skip


def lexicon() -> dict[str, list[str]]:
    """Return each CMUdict headword's first pronunciation as phonemes without stress marks."""
    out: dict[str, list[str]] = {}
    for line in CMU.read_text(encoding="utf-8").splitlines():
        word, *ph = line.split("#")[0].split()
        if "(" not in word:
            out[word.upper()] = [p.rstrip("012") for p in ph]
    return out


RUNE_SPELLINGS = {"C": ("C", "K"), "U": ("U", "V"), "NG": ("NG", "ING"), "IA": ("IA", "IO"), "EO": ("EO",)}


def lookup(w: str, *, lex: dict[str, list[str]]) -> list[str] | None:
    """Return w's phonemes, trying the English spellings a rune word can stand for (C or K, U or V, NG or ING)."""
    if w in lex:
        return lex[w]
    parts = re.findall(r"NG|IA|C|U|[A-Z]", w)
    if len(parts) > 14:
        return None
    for spelt in itertools.product(*(RUNE_SPELLINGS.get(c, (c,)) for c in parts)):
        if (v := "".join(spelt)) in lex:
            return lex[v]
    return None


def transcribe(ws: list[str], *, lex: dict[str, list[str]], table: dict[str, str]) -> tuple[list[list[int]], float]:
    """Return each word in runes by phoneme, spelt where CMUdict lacks it, and the share spelt."""
    out, miss = [], 0
    for w in ws:
        if (ph := lookup(w=w, lex=lex)) is not None:
            out.append([lp.LATIN.index(r) for p in ph for r in table[p].split()])
        else:
            miss += 1
            out.append(runes(w))
    return out, miss / max(len(ws), 1)


def solved_words() -> tuple[list[str], list[bool]]:
    """Return the solved plaintext's words in Latin letters and whether each opens a unit (#300's marks)."""
    ws, first = [], []
    for i, plain in zip(lp.SOLVED_PLAIN, lp.plain_segments(), strict=True):
        at = 0
        for u in re.split(MARKS, TEXTS[i].replace("/", "")):
            n = sum(1 for w in re.split(r"[-&%§\"]+", u) if any(c in lp.IDX for c in w))
            ws += [lp.latin(w) for w in plain[at : at + n]]
            first += [j == 0 for j in range(n)]
            at += n
        if at != len(plain):
            raise ValueError(f"segment {i}: {at} words by unit marks against {len(plain)} plaintext words")
    return ws, first


def main() -> None:
    """Test phonemic transcriptions against the unsolved word shape with the power of #478."""
    rng = np.random.default_rng(598)
    real = [u for i in lp.UNSOLVED for u in rune_units(i=i)]
    lo, hi = interval(real, n=len(real), rng=rng)
    print(f"python {sys.version.split()[0]}; low {np.round(lo, 3)}; high {np.round(hi, 3)}", flush=True)
    lex = lexicon()
    texts = {n: tokens((lp.RAW / "gutenberg" / f"{n}.txt").read_text(encoding="utf-8", errors="ignore")) for n in PROSE}
    texts["Burton"] = tokens(
        (lp.RAW / "corpora" / "early" / "pg10800.txt").read_text(encoding="utf-8", errors="ignore")
    )
    texts["solved"] = solved_words()
    print(f"lexicon {len(lex)} words", flush=True)
    for tag, (ws, first) in texts.items():
        for form, table in (("spelt", None), ("one", ONE), ("two", TWO)):
            rs, miss = ([runes(w) for w in ws], 0.0) if table is None else transcribe(ws=ws, lex=lex, table=table)
            keep = [i for i, r in enumerate(rs) if r]
            ln, fi = np.array([len(rs[i]) for i in keep]), np.array([first[i] for i in keep])
            got = shape(ln, fi)
            pw = power(ln, fi, rng) if tag != "solved" else float("nan")
            print(
                f"{tag} {form}: words {len(ln)}; spelt share {miss:.3f}; shape {np.round(got, 3)}; "
                f"inside {bool(np.all((lo <= got) & (got <= hi)))}; power {pw:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    sys.exit(main())
