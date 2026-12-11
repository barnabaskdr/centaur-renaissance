"""Decrypt the solved segments with their published keys and score the output against the published plaintext
vocabulary.
"""

from liber_primus.core import gematria as lp

VOCAB = {lp.norm_english(w) for w in lp.TRANSLATION.read_text(encoding="utf-8").split()} - {""}


def key_runes(word):
    """Return the key runes of a word."""
    word = lp.norm_english(word)
    out, i = [], 0
    while i < len(word):
        two = word[i : i + 2]
        if two in lp.LATIN and len(two) == 2:
            out.append(lp.LATIN.index(two))
            i += 2
        else:
            out.append(lp.LATIN.index(word[i]))
            i += 1
    return out


def solve(seg_words: list[list[int]], *, how: lp.Method, interrupt_mode: str) -> list[list[int]]:
    """Return the decrypted words of a segment under its method and interrupt mode."""
    flat = [r for w in seg_words for r in w]
    inter = {i for i, c in enumerate(flat) if c == lp.F} if interrupt_mode == "all-F" else set()
    if interrupt_mode == "beam":
        key = key_runes(how.key) if how.name == "vig" else lp.key_stream(len(flat), kind="totient")
        p, inter = lp.beam_decrypt(flat, sign=1, shift=0, key=key, model=MODEL, width=64)
        print(f"    beam interrupters at {len(inter)} of {flat.count(lp.F)} cipher F runes")
    elif how.name == "plain":
        p = flat
    elif how.name == "atbash":
        p = lp.decrypt(flat, sign=-1, shift=28 + how.shift, key=None, interrupt=set())
    elif how.name == "vig":
        p = lp.decrypt(flat, sign=1, shift=0, key=key_runes(how.key), interrupt=inter)
    else:
        p = lp.decrypt(flat, sign=1, shift=0, key=lp.key_stream(len(flat), kind="totient"), interrupt=inter)
    out, k = [], 0
    for w in seg_words:
        out.append(p[k : k + len(w)])
        k += len(w)
    return out


def plain_streams():
    """Return the plain streams of the segments with a known method."""
    segs = lp.segments()
    out = []
    for i, m in lp.KNOWN.items():
        flat = [r for w in segs[i][0] for r in w]
        if m.name == "plain":
            out.append(flat)
        elif m.name == "atbash":
            out.append(lp.decrypt(flat, sign=-1, shift=28 + m.shift, key=None, interrupt=set()))
    return out


MODEL = lp.NGram(plain_streams())


def word_hit(words):
    """Return the share of words found in the published vocabulary."""
    return sum(lp.norm_rune_word(w) in VOCAB for w in words) / len(words)


def main():
    """Decrypt each solved segment in every interrupt mode and print the hit share."""
    segs = lp.segments()
    print(f"plaintext vocabulary: {len(VOCAB)} normalised word types from the iddqd translation")
    for i, how in lp.KNOWN.items():
        words, method, arg = segs[i][0], how.name, how.key or how.shift
        for mode in ("none", "all-F", "beam"):
            if method in ("plain", "atbash") and mode != "none":
                continue
            p = solve(words, how=how, interrupt_mode=mode)
            raw = word_hit(words)
            print(
                f"seg {i:2d} {method:8s} {arg!s:14s} interrupt={mode:5s} words-in-vocab {word_hit(p):.3f} (ciphertext {raw:.3f})"
            )
            print(f"    {' '.join(lp.latin(w) for w in p[:14])}")


main()
