"""Roadmap #014: a bug in 3301's own tool. #005.2's model of the solved pages' tool (c = p + k mod 29, F in clear with
the key held, the key restarting per segment) takes one mutation at a time, under each of the solved pages' keys and
a random key. Each variant is fingerprinted on 200 P&P texts in the unsolved pages' layout.
Usage: lab.py run cicada-liber-primus liber_primus.bounds.other_ciphers.tool_bug_mutations
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.other_ciphers import alberti_disk as la
from liber_primus.bounds.other_ciphers import alternative_groups as n1
from liber_primus.core import gematria as lp
from liber_primus.forensics.provenance import tool_quirks as p2

N = lp.N
F = lp.F
TEXTS = 200
MUTATIONS = (
    "none",
    "R1 key per Latin letter",
    "R2 key steps at word separators",
    "R3 F in clear, key advances",
    "R4 output F re-enciphered",
    "R5 modulus 31, overflow re-enciphered",
    "R5 modulus 32, overflow re-enciphered",
    "R6 doublet check against previous plaintext",
    "R7 doublet check redraws once",
    "R8 doublet check two back",
    "R9 doublet check reset at word starts",
    "R9 doublet check reset after F",
    "R10 key resets per line",
    "R10 key resets per page",
    "R11 p - k on alternate words",
)
LETTERS = np.array([len(x) for x in lp.LATIN])


def keys() -> dict[str, np.ndarray | None]:
    """Return the named keys (DIVINITY, FIRFUMFERENFE, primes and others) to mutate under."""
    primes = np.array(lp.primes(20_000), dtype=np.int64)
    return {
        "DIVINITY": np.array(p2.key_runes("DIVINITY")),
        "FIRFUMFERENFE": np.array(p2.key_runes("FIRFUMFERENFE")),
        "primes": primes % N,
        "phi(prime)": (primes - 1) % N,
        "random": None,
    }


def encipher(p: np.ndarray, *, ws: np.ndarray, mut: str, key: np.ndarray | None, rng) -> np.ndarray:
    """Encipher one text in la.T's layout under one mutation; key None draws a fresh uniform key element each step."""
    first, line, page = la.T.starts["segment"], la.T.starts["line"], la.T.starts["page"]
    draw = (lambda j: int(rng.integers(N))) if key is None else (lambda j: int(key[j % len(key)]))
    out = np.empty_like(p)
    j, word, prev_p, last_f = 0, 0, -1, False
    for i in range(len(p)):
        x = int(p[i])
        if first[i] or (mut == "R10 key resets per line" and line[i]) or (mut == "R10 key resets per page" and page[i]):
            j = 0
        if first[i]:
            word, prev_p, last_f = 0, -1, False
        elif ws[i]:
            word += 1
            if mut.startswith("R2"):
                j += 1
        if x == F and not mut.startswith("R4"):
            out[i], prev_p, last_f = F, x, True
            if mut.startswith("R3"):
                j += 1
            continue
        sign = -1 if mut.startswith("R11") and word % 2 else 1
        mod = 31 if "31" in mut else 32 if "32" in mut else N

        def step() -> int:
            nonlocal j
            c = (x + sign * draw(j)) % mod  # noqa: B023 called only within this iteration
            j += int(LETTERS[x]) if mut.startswith("R1 ") else 1  # noqa: B023 called only within this iteration
            return c

        c = step()
        while c >= N or (mut.startswith("R4") and c == F):
            c = step()
        before = out[i - 1] if i and not first[i] else -1
        if mut.startswith("R6"):
            while c == prev_p:
                c = step()
        elif mut.startswith("R7"):
            if c == before:
                c = step()
        elif mut.startswith("R8"):
            two = out[i - 2] if i >= 2 and not first[i] and not first[i - 1] else -1
            while c == two:
                c = step()
        elif mut.startswith("R9"):
            skip = (mut.endswith("word starts") and ws[i]) or (mut.endswith("after F") and last_f)
            while not skip and c == before:
                c = step()
        out[i], prev_p, last_f = c, x, False
    return out


def variant(item: tuple[str, str]) -> tuple:
    """Fingerprint English texts enciphered under one mutation and key and list the values it misses."""
    mut, kname = item
    key = keys()[kname]
    rng = np.random.default_rng(3301)
    stream, ws_all = la.english_text()
    n = len(la.T.c)
    obs = n1.fp(c=la.T.c, ws=la.T.starts["word"])
    fps, shares = [], []
    pair = ~la.T.starts["segment"][1:]
    for o in rng.integers(0, len(stream) - n, size=TEXTS):
        ws = ws_all[o : o + n]
        c = encipher(p=stream[o : o + n], ws=ws, mut=mut, key=key, rng=rng)
        fps.append(n1.fp(c=c, ws=ws))
        shares.append(float(np.mean((c[1:] == c[:-1])[pair])))
    stats = [k for k in obs if k != "pairs"]
    bad = [
        k
        for k in stats
        if not np.percentile([f[k] for f in fps], 2.5) <= obs[k] <= np.percentile([f[k] for f in fps], 97.5)
    ]
    return mut, kname, float(np.mean(shares)), bad


def main() -> None:
    """Fingerprint every mutation and key pair and list the survivors."""
    items = [(m, k) for m in MUTATIONS for k in keys()]
    print(f"python {sys.version.split()[0]}; layout {len(la.T.c)} runes; variants {len(items)}; texts each {TEXTS}")
    obs = n1.fp(c=la.T.c, ws=la.T.starts["word"])
    print(f"observed: {', '.join(f'{k} {v:.4f}' for k, v in obs.items() if k != 'pairs')}")
    survivors = []
    with ProcessPoolExecutor(max_workers=12) as pool:
        for mut, kname, share, bad in pool.map(variant, items):
            print(
                f"{mut} | {kname}: doublet share {share:.4f}; {'fails ' + str(bad) if bad else 'SURVIVES'}", flush=True
            )
            if not bad:
                survivors.append((mut, kname))
    print(f"survivors: {survivors or 'none'}")


if __name__ == "__main__":
    main()
