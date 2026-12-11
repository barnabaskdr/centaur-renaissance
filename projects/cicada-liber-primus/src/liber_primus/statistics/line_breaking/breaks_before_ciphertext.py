"""Roadmap #046: whether the unsolved breaks depend on which runes were drawn, and whether the solved enciphered pages
were broken on their ciphertext or their plaintext widths.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_breaking.breaks_before_ciphertext
"""

import re
import sys
from functools import partial

import numpy as np
from scipy.stats import binomtest

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import line_structure as aa4
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.forensics.line_breaking import separator_width_fit as af1
from liber_primus.forensics.line_breaking import tex_demerit_wrap as ag3
from liber_primus.statistics.line_breaking import advance_width_fit as av
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

STRETCH = 50
BEARING = 15
NEAR = 0.01
HIT = -4.50
WIDTH = 64
ALPHA = 0.05
DRAWS = 200
KEYS = {
    0: lp.Method(name="atbash", shift=0),
    3: lp.Method(name="atbash", shift=3),
    1: lp.Method(name="vig", key="DIUINITY"),
    5: lp.Method(name="vig", key="FIRFUMFERENFE"),
    16: lp.Method(name="totient"),
}


def lines(seg: int) -> list[list[str]]:
    """Return each page of one segment as lines of runes and separators, as af1.pages does for the unsolved ones."""
    out = []
    for s, page in t3.pages():
        if s == seg:
            ls = [re.sub(rf"[^{lp.RUNES}{re.escape(aa4.SEPARATORS)}]", "", x) for x in page.split("/")]
            out.append([x for x in ls if any(c in lp.IDX for c in x)])
    return out


def paragraphs(pages: list[list[str]]) -> tuple[list[list[list[str]]], list[set[int]]]:
    """Return #028.3's page-cut paragraphs and their inner breaks for the given pages."""
    paras, scored, para, keep = [], [], [], set()
    for ls in pages:
        if para:
            paras.append(para)
            scored.append(keep)
            para, keep = [], set()
        for k, x in enumerate(ls):
            ws = [w for w in re.split(rf"[{re.escape(aa4.SEPARATORS)}]", x) if w]
            if para and k:
                keep.add(sum(len(line) for line in para))
            para.append(ws)
            if x[-1] in aa4.ENDS:
                paras.append(para)
                scored.append(keep)
                para, keep = [], set()
    if para:
        paras.append(para)
        scored.append(keep)
    return paras, scored


def decipher(seg: int, *, cipher: list[int], model: lp.NGram) -> tuple[list[int], float]:
    """Decipher a solved segment and return its plaintext with its model score."""
    how = KEYS[seg]
    if how.name == "atbash":
        plain = t3.plain(seg=seg, r=cipher)
        return plain, model.score(plain)
    if how.name == "vig":
        key = [lp.LATIN.index(ch) for ch in how.key]
    else:
        key = lp.key_stream(cipher_len=len(cipher), kind=how.name)
    found = []
    for sign_key in (1, -1):
        plain, _ = lp.beam_decrypt(
            cipher=cipher, sign=1, shift=0, key=[sign_key * k for k in key], model=model, width=WIDTH
        )
        found.append((plain, model.score(plain)))
    return max(found, key=lambda x: x[1])


def recode(paras: list, *, stream: list[int]) -> list:
    """Return the paragraphs with their runes replaced, in order, by the given rune stream."""
    out, i = [], 0
    for p in paras:
        q = []
        for ln in p:
            row = []
            for wd in ln:
                row.append("".join(lp.RUNES[r] for r in stream[i : i + len(wd)]))
                i += len(wd)
            q.append(row)
        out.append(q)
    return out


def hits(paras: list, scored: list[set[int]], wt: np.ndarray, space: float) -> list[bool]:
    """Return per-line whether the rewrap reproduces each break."""
    limit = max(sum(wt[[lp.IDX[c] for c in wd]].sum() for wd in x) + space * (len(x) - 1) for p in paras for x in p)
    out = []
    for p, keep in zip(paras, scored, strict=True):
        w = np.array([wt[[lp.IDX[c] for c in wd]].sum() for ln in p for wd in ln])
        got = ag3.wrap(w=w, space=space, limit=limit, cost=partial(ag3.tex, stretch=STRETCH))
        out += [b in got for b in sorted(keep)]
    return out


def main() -> None:
    """Test the unsolved breaks against rune draws and the solved pages on both widths."""
    rng = np.random.default_rng(3301)
    gw, space = ae2.widths(), af1.fit()
    paras, scored, _ = ag3.runs(join=False)
    odd, so = paras[1::2], scored[1::2]
    base = av.share(paras=odd, scored=so, gw=gw, space=space, c=BEARING)
    flat = av.share(paras=odd, scored=so, gw=np.full(lp.N, gw.mean()), space=space, c=BEARING)
    print(f"python {sys.version.split()[0]}; separator {space:.0f} px")
    print(f"AY1 held out: ink + {BEARING} px {base:.3f}; identical widths {flat:.3f}")
    print(f"   rune identity carries no information {flat >= base - NEAR}")
    model = lp.NGram(streams=[[r for w in ws for r in w] for ws in lp.plain_segments()])
    pool: dict[int, list[list[int]]] = {}
    for ws in lp.plain_segments():
        for w in ws:
            pool.setdefault(len(w), []).append(w)
    ciph, cp, ps = [], [], []
    print("AY2 solved enciphered segments:")
    for seg in KEYS:
        pp, ss = paragraphs(pages=lines(seg=seg))
        cipher = [lp.IDX[c] for p in pp for ln in p for wd in ln for c in wd]
        text, score = decipher(seg=seg, cipher=cipher, model=model)
        ok = score >= HIT
        print(
            f"   segment {seg}: runes {len(cipher)}, paragraphs {len(pp)}, breaks {sum(map(len, ss))}; "
            f"decryption {score:.3f}; counted {ok}"
        )
        if ok:
            cp += pp
            ps += recode(paras=pp, stream=text)
            ciph += [ss]
    scored_all = [s for group in ciph for s in group]
    wt = gw + BEARING
    a = np.array(hits(paras=cp, scored=scored_all, wt=wt, space=space))
    b = np.array(hits(paras=ps, scored=scored_all, wt=wt, space=space))
    only_c, only_p = int(np.sum(a & ~b)), int(np.sum(~a & b))
    p = float(binomtest(k=only_p, n=only_c + only_p, p=0.5).pvalue) if only_c + only_p else 1.0
    verdict = "plaintext" if p < ALPHA and only_p > only_c else "ciphertext" if p < ALPHA else "undecided"
    print(f"   breaks {len(a)}: ciphertext widths {a.mean():.3f}, plaintext widths {b.mean():.3f}")
    print(f"   only ciphertext {only_c}, only plaintext {only_p}; McNemar p {p:.4f}; lines set on the {verdict}")
    draws = []
    for _ in range(DRAWS):
        words = [w for p_ in ps for ln in p_ for w in ln]
        swap = [
            pool[len(w)][int(rng.integers(len(pool[len(w)])))] if len(w) in pool else [lp.IDX[c] for c in w]
            for w in words
        ]
        draws.append(
            np.mean(
                hits(paras=recode(paras=ps, stream=[r for w in swap for r in w]), scored=scored_all, wt=wt, space=space)
            )
        )
    draws = np.array(draws)
    print(f"AY3 random same-length plaintexts {DRAWS}: mean {draws.mean():.3f}, sd {draws.std():.3f}")
    print(
        f"   true plaintext {b.mean():.3f}: percentile {np.mean(draws < b.mean()) * 100:.1f}, "
        f"z {(b.mean() - draws.mean()) / draws.std():+.2f}; ciphertext z {(a.mean() - draws.mean()) / draws.std():+.2f}"
    )


if __name__ == "__main__":
    main()
