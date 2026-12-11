"""Roadmap #140: the held texts re-spelt as 3301's tool might have spelt them, as key streams for #135's search
(`KEY_TEXTS=spelling`); `WINDOW=1` calibrates the best 100-rune window's trigram score on #137's stretch-corrupted
keys (env flags, since prime_differential.py parses argv at import).
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.alphabet_and_transposition.retranscribed_texts
"""

import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import DIGRAPHS, SINGLE
from liber_primus.core import gematria as lp
from liber_primus.keysearch.book_codes_and_word_keys import tiered_book_codes as r77
from liber_primus.keysearch.scoring_floors import joint_closeness_score as r137
from liber_primus.keysearch.scoring_floors import planted_segment_floors as y1
from liber_primus.keysearch.scoring_floors import search_closeness_calibration as x1
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt

# letters: no digraph runes; thng: only TH and NG (ING) as one rune; cw: every digraph, with Q as CW, not C
SPELLINGS = {"letters": (), "thng": ("ING", "TH", "NG"), "cw": tuple(d for d, _ in DIGRAPHS)}
WINDOW, STEP = 100, 25


def spell(text: str, *, spelling: str) -> list[list[int]]:
    """Return the text's rune words under one spelling."""
    names = dict(DIGRAPHS)
    digraphs = SPELLINGS[spelling]
    out = []
    for w in re.findall(r"[A-Z]+", text.upper().replace("Q", "CW" if spelling != "thng" else "C")):
        runes, i = [], 0
        while i < len(w):
            d = next((d for d in digraphs if w.startswith(d, i)), None)
            if d:
                runes.append(lp.LATIN.index(names[d]))
                i += len(d)
            else:
                runes.append(lp.LATIN.index(SINGLE.get(w[i], w[i])))
                i += 1
        out.append(runes)
    return out


@cache
def streams() -> dict[str, np.ndarray]:
    """Return the tier 1-2 texts' streams under each spelling, forwards and reversed, less any the held set has."""
    held = {**r77.tiers()[0], **r77.tiers()[1]}
    seen = {k.astype(np.int64).tobytes() for ws in held.values() for k in k1.transforms(ws=ws).values()}
    out = {}
    for name, text in sorted(r77.raw().items()):
        if name not in held:
            continue
        for spelling in SPELLINGS:
            ws = spell(text=text, spelling=spelling)
            for direction, w in (("", ws), (" reversed", [x[::-1] for x in ws[::-1]])):
                for t, k in k1.transforms(ws=w).items():
                    k = k.astype(np.int64)
                    if len(k) > 2_000 and (b := k.tobytes()) not in seen:
                        seen.add(b)
                        out[f"{name} [{spelling}]{direction} :: {t}"] = k
    return out


def _best_window(p: list[int], *, m: lp.NGram) -> float:
    return max(m.score(p[a : a + WINDOW]) for a in range(0, len(p) - WINDOW + 1, STEP))


def _trial(job: tuple[float, int]) -> tuple[float, float]:
    f, seed = job
    _, c, m, k, _ = y1.setting()
    rng = np.random.default_rng(seed)
    bad = x1.corrupt if f == 0 else r137.blocks
    sc, p = decrypt(c, k=bad(k=k, f=f, lo=x1.OFF, hi=x1.OFF + 2 * len(c) + 8, rng=rng), off=x1.OFF, sign=1, model=m)
    return sc, _best_window(p=list(p), m=m)


def window() -> None:
    """Print the whole-segment and best-window floors for keys right in 50-rune stretches."""
    with ProcessPoolExecutor(max_workers=12) as pool:
        wrong = np.array(list(pool.map(_trial, [(0.0, 10**6 + t) for t in range(r137.WRONG)], chunksize=20)))
        top = wrong.max(axis=0)
        print(f"wrong maxima: whole {top[0]:.3f}, best window {top[1]:.3f}")
        means = []
        for f in np.round(np.arange(0.05, 0.55, 0.05), 2):
            r = np.array(list(pool.map(_trial, [(float(f), 2000 * int(f * 100) + t) for t in range(r137.TRIALS)])))
            means.append((f, *r.mean(axis=0)))
            print(f"   stretches f {f:.2f}: whole {r[:, 0].mean():.3f}, best window {r[:, 1].mean():.3f}")
    for j, name in ((1, "whole"), (2, "best window")):
        floor = next((float(row[0]) for row in means if row[j] > top[j - 1]), None)
        print(f"{name} floor {floor}")


if __name__ == "__main__":
    print(f"python {sys.version.split()[0]}", flush=True)
    if os.environ.get("WINDOW") == "1":
        window()
    else:
        s = streams()
        print(f"spelling streams {len(s)}; runes {sum(map(len, s.values())):,}")
