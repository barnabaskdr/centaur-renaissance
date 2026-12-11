"""Round #554: RC4 and Spritz over a 29-rune state, keyed by #004.2's in-book phrases, spelt as runes (#140's cw
spelling) or as their bytes mod 29, dropping 0, 29 or 290 outputs. Spritz is generalised from N = 256 by absorbing
each key rune as one symbol. #004.2's skip beam over offsets 0-31. Stages: control, real.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.hash_and_cipher_keys.rc_four_over_rune_state
"""

import os
import re
from concurrent.futures import ProcessPoolExecutor
from math import gcd

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.alphabet_and_transposition.retranscribed_texts import spell
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N = lp.N
DROPS = (0, 29, 290)
NKEY = max(DROPS) + d2.OFFSETS + 2 * d2.HEAD + 8


def rc4(key: list[int], n: int) -> list[int]:
    """Return n outputs of RC4 over the 29-rune state for a key."""
    s, j = list(range(N)), 0
    for i in range(N):
        j = (j + s[i] + key[i % len(key)]) % N
        s[i], s[j] = s[j], s[i]
    out, i, j = [], 0, 0
    for _ in range(n):
        i = (i + 1) % N
        j = (j + s[i]) % N
        s[i], s[j] = s[j], s[i]
        out.append(s[(s[i] + s[j]) % N])
    return out


class Spritz:
    """Rivest and Schuldt's Spritz (2014) at N = 29; a key rune x swaps S[a] with S[N // 2 + x]."""

    def __init__(self) -> None:
        self.s, self.i, self.j, self.k, self.z, self.a, self.w = list(range(N)), 0, 0, 0, 0, 0, 1

    def update(self) -> None:
        """Advance the Spritz state by one step."""
        s = self.s
        self.i = (self.i + self.w) % N
        self.j = (self.k + s[(self.j + s[self.i]) % N]) % N
        self.k = (self.i + self.k + s[self.j]) % N
        s[self.i], s[self.j] = s[self.j], s[self.i]

    def whip(self) -> None:
        """Run 2N updates of the Spritz state and advance its coprime step."""
        for _ in range(2 * N):
            self.update()
        self.w += 1
        while gcd(self.w, N) != 1:
            self.w += 1

    def crush(self) -> None:
        """Swap the Spritz state entries that are out of order against their mirror."""
        s = self.s
        for v in range(N // 2):
            if s[v] > s[N - 1 - v]:
                s[v], s[N - 1 - v] = s[N - 1 - v], s[v]

    def shuffle(self) -> None:
        """Shuffle the Spritz state by whip, crush, whip, crush and whip."""
        self.whip()
        self.crush()
        self.whip()
        self.crush()
        self.whip()
        self.a = 0

    def absorb(self, x: int) -> None:
        """Absorb one key rune into the Spritz state, shuffling when half full."""
        if self.a == N // 2:
            self.shuffle()
        s, t = self.s, (N // 2 + x) % N
        s[self.a], s[t] = s[t], s[self.a]
        self.a += 1

    def squeeze(self, n: int) -> list[int]:
        """Return n Spritz outputs, shuffling first if input was absorbed."""
        if self.a > 0:
            self.shuffle()
        out = []
        for _ in range(n):
            self.update()
            self.z = self.s[(self.j + self.s[(self.i + self.s[(self.z + self.k) % N]) % N]) % N]
            out.append(self.z)
        return out


def spritz(key: list[int], n: int) -> list[int]:
    """Return n Spritz outputs for a key."""
    sp = Spritz()
    for x in key:
        sp.absorb(x)
    return sp.squeeze(n)


def phrases() -> dict[str, dict[str, list[int]]]:
    """Return each in-book phrase spelt as runes or as bytes mod 29."""
    out = {}
    for b in d2.seeds():
        try:
            t = b.decode()
        except UnicodeDecodeError:
            continue
        if re.fullmatch(r"[0-9a-f]+", t) or not re.search(r"[A-Za-z]", t):
            continue
        runes = [r for w in spell(t, spelling="cw") for r in w]
        if runes:
            out[t] = {"runes": runes, "bytes": [x % N for x in b]}
    return out


def keys(forms: dict[str, list[int]]) -> list[tuple[str, list[int]]]:
    """Return the RC4 and Spritz key streams of a phrase for every spelling and drop."""
    out = []
    for form, key in forms.items():
        for name, gen in (("RC4", rc4), ("Spritz", spritz)):
            raw = gen(key, NKEY)
            out += [(f"{name} {form} drop {d}", raw[d:]) for d in DROPS]
    return out


def work(job: tuple[str, dict[str, list[int]]]) -> list[tuple]:
    """Return the scores of every key stream of a phrase on every head and permuted copy."""
    phrase, forms = job
    out = []
    for kname, k in keys(forms):
        for i, c, cn in d2.CIPHERS:
            sc, desc = d2.best_over(c, k=k, model=d2.MODEL)
            scn, _ = d2.best_over(cn, k=k, model=d2.MODEL)
            out.append((sc, scn, phrase[:40], kname, i, desc))
    return out


def main() -> None:
    """Run the control and, at the real stage, every phrase and generator on the heads and copies."""
    stage = os.environ["STAGE"]
    ph = phrases()
    sample = rc4([1, 2, 3], 20000) + spritz([1, 2, 3], 20000)
    print(f"phrases {len(ph)}; keys per phrase 12; output IoC {lp.ioc(np.array(sample)):.4f}", flush=True)
    held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
    for name in ("RC4 runes drop 0", "Spritz runes drop 290"):
        k = dict(keys(ph["divinity"]))[name]
        c = k1.encipher(plain=d2.plain[3][: d2.HEAD], k=np.array(k), off=7)
        sc, desc = d2.best_over(c, k=k, model=held)
        print(f"control divinity {name} at offset 7: {sc:.3f} ({desc[:22]}); hit {sc >= d2.HIT}", flush=True)
    if stage != "real":
        return
    rules_clean("554")
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(work, list(ph.items()), chunksize=4) for r in rs]
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(f"decodes {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}, hits {(real >= d2.HIT).sum()}")
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"  {r[0]:.3f} (null {r[1]:.3f}) seg {r[4]} {r[2]!r} {r[3]} {r[5]}", flush=True)


if __name__ == "__main__":
    main()
