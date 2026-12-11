"""Roadmap #016.1–#016.3: the prime-sentence validator's power and error sensitivity, which text unit carries the prime
constraint, and page 48's square used three more ways: its rows and columns as keys, its centred block as a grille
over the other pages, and every page's own 11 x 11 sums against 3301's numbers.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.prime_numerology.prime_validator_power
"""

import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import binom

from liber_primus.bounds.additive_keys.marker_rune import runes as latin_runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys.loose_ends_as_instructions import is_prime
from liber_primus.keysearch.grid_and_square_ciphers import page_square_row_column_key as t21
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

N = lp.N
SHUFFLES = 1000
NUMBERS = {13, 29, 167, 503, 509, 563, 569, 761, 991, 1033, 1136, 1231, 3301}


def solved_sentences() -> list[list[list[int]]]:
    """Return solved sentences as lists of plaintext rune words."""
    pg = t3.pages()
    out = []
    for s in lp.SOLVED_PLAIN:
        text = "".join(p for x, p in pg if x == s)
        for sent in text.split("."):
            ws = [t3.plain(seg=s, r=t3.runes(w)) for w in re.split(r"[-&/,;:\"\s]+", sent)]
            if ws := [w for w in ws if w]:
                out.append(ws)
    return out


def share(sums: list[int]) -> float:
    """Return the share of prime sums."""
    return float(np.mean([is_prime(int(x)) for x in sums]))


def u1(rng: np.random.Generator) -> None:
    """Measure the validator power and its sensitivity to errors."""
    sents = solved_sentences()
    flat = [r for ws in sents for w in ws for r in w]
    words = [t3.gsum(w) for ws in sents for w in ws]
    cuts = np.cumsum([len(ws) for ws in sents])[:-1]
    chance = np.mean([share([int(x.sum()) for x in np.split(rng.permutation(words), cuts)]) for _ in range(SHUFFLES)])
    need = next(n for n in range(5, 500) if binom.sf(int(np.ceil(0.472 * n)) - 1, n, chance) < 0.001)
    print(
        f"U1: chance rate {chance:.3f}; sentences needed at a 0.472 share for p < 0.001: {need}; solved runes {len(flat)}"
    )
    for e in (1, 2, 5):
        sums = []
        for ws in sents:
            r = np.array([x for w in ws for x in w])
            idx = rng.choice(len(r), min(e, len(r)), replace=False)
            r[idx] = (r[idx] + rng.integers(1, N, len(idx))) % N
            sums.append(t3.gsum(list(r)))
        print(f"   {e} wrong key rune(s) per sentence: prime share {share(sums):.3f}")
    pg = t3.pages()
    unsolved = sum(len([x for x in "".join(p for s, p in pg if s == u).split(".") if t3.runes(x)]) for u in lp.UNSOLVED)
    print(f"   unsolved period-marked sentences: {unsolved}")


def u2(rng: np.random.Generator) -> None:
    """Find which text unit carries the prime constraint."""
    pg = t3.pages()
    units = {"word": [], "line": [], "page": [], "section": []}
    for s in lp.SOLVED_PLAIN:
        pages = [p for x, p in pg if x == s]
        text = "".join(pages)
        units["word"] += [t3.plain(seg=s, r=t3.runes(w)) for w in re.split(r"[-.&/,;:\"\s%]+", text) if t3.runes(w)]
        units["line"] += [t3.plain(seg=s, r=t3.runes(x)) for x in re.split(r"[/%]", text) if t3.runes(x)]
        units["page"] += [t3.plain(seg=s, r=t3.runes(p)) for p in pages if t3.runes(p)]
        units["section"].append(t3.plain(seg=s, r=t3.runes(text)))
    print("U2: prime share by unit (Bonferroni over 3 tested units: p < 0.0167)")
    for name in ("word", "line"):
        us = units[name]
        obs = share([t3.gsum(u) for u in us])
        flat = np.array([r for u in us for r in u])
        cuts = np.cumsum([len(u) for u in us])[:-1]
        null = np.array(
            [
                share([int(t3.VALUES[x].sum()) for x in np.split(rng.permutation(flat), cuts)])
                for _ in range(SHUFFLES // 5)
            ]
        )
        print(
            f"   {name}s ({len(us)}): {obs:.3f} against rune shuffles {null.mean():.3f}; p {(null >= obs).mean():.4f}"
        )
    lines = re.findall(r"^\d+\.\d+\.\d+\.\d+\s+(.+)$", t3.TRANSLATION.read_text(encoding="utf-8"), flags=re.M)
    clauses = []
    for line in lines:
        for c in re.split(r"[,;:]", line):
            if ws := [int(t3.VALUES[latin_runes(w)].sum()) for w in re.findall(r"[A-Z]+", c.upper())]:
                clauses.append(ws)
    obs = share([sum(c) for c in clauses])
    flat = np.array([x for c in clauses for x in c])
    cuts = np.cumsum([len(c) for c in clauses])[:-1]
    null = np.array([share([int(x.sum()) for x in np.split(rng.permutation(flat), cuts)]) for _ in range(SHUFFLES)])
    print(
        f"   clauses ({len(clauses)}): {obs:.3f} against word reshuffles {null.mean():.3f}; p {(null >= obs).mean():.4f}"
    )
    for name in ("page", "section"):
        sums = [t3.gsum(u) for u in units[name]]
        print(f"   {name}s ({len(sums)}): prime share {share(sums):.3f} (reported only); sums {sums[:12]}")


def line_keys(m: np.ndarray) -> dict[str, list[int]]:
    """Return the keys that page 48 rows and columns give, forward and backward."""
    out = {}
    lines = {f"row {i}": m[i] for i in range(11)} | {f"column {j}": m[:, j] for j in range(11)}
    for name, v in lines.items():
        for way, seq in (("forward", list(v)), ("backward", list(v[::-1]))):
            for val, f in (
                ("index", lambda x: x),
                ("value", lambda x: t21.VALUES[x] % N),
                ("phi", lambda x: t21.PHI[x] % N),
            ):
                k = [int(f(x)) for x in seq]
                out[f"{name} {way} {val}"] = k
                out[f"{name} {way} {val} atbash"] = [N - 1 - x for x in k]
    return out


def masks() -> dict[str, np.ndarray]:
    """Return the border and block masks of the centred grille."""
    border = np.zeros((11, 11), bool)
    border[3:8, 3:8] = True
    border[4:7, 4:7] = False
    full = np.zeros((11, 11), bool)
    full[3:8, 3:8] = True
    return {"centred 5x5 border": border, "centred 5x5 block": full}


def grille_streams(mask: np.ndarray, *, pages: dict[int, list[np.ndarray]]) -> list[np.ndarray]:
    """Read each page grid through a mask into one stream per segment."""
    return [np.concatenate([p[:121].reshape(11, 11)[mask] for p in ps if len(p) >= 121]) for ps in pages.values()]


def u3(rng: np.random.Generator) -> None:
    """Test page 48 square as keys, as a grille and as 11 x 11 sums against 3301 numbers."""
    m = t21.square()
    ks = line_keys(m)
    ctrl = k1.controls()["K5"]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(k1._work_cyclic, ks.items()) for r in rs]
        k1.report(label=f"U3a page 48 rows and columns as repeating keys, skip rule ({len(ks)})", rows=rows, ctrl=ctrl)
        rows = [r for rs in pool.map(t21._work_f, ks.items()) for r in rs]
        k1.report(label=f"U3a page 48 rows and columns as repeating keys, F rule ({len(ks)})", rows=rows, ctrl=ctrl)
    pages = {s: ps for s, ps in t22_pages().items() if any(len(p) >= 121 for p in ps)}
    model = d2.MODEL
    for name, mask in masks().items():
        real = max(model.score(s) for s in grille_streams(mask=mask, pages=pages) if len(s) >= 3)
        null = []
        for _ in range(SHUFFLES):
            rm = np.zeros(121, bool)
            rm[rng.choice(121, int(mask.sum()), replace=False)] = True
            null.append(
                max(model.score(s) for s in grille_streams(mask=rm.reshape(11, 11), pages=pages) if len(s) >= 3)
            )
        print(
            f"U3b grille {name}: best segment {real:.3f}; random-mask max {max(null):.3f}; hit {real >= k1.HIT and real > max(null)}"
        )
    obs, null, found = 0, np.zeros(SHUFFLES, int), []
    for s, ps in pages.items():
        for n, p in enumerate(ps):
            if len(p) < 121:
                continue
            sums = square_sums(p[:121])
            obs += sum(v in NUMBERS for v in sums.values())
            found += [f"segment {s} page {n} {k} {v}" for k, v in sums.items() if v in NUMBERS]
            for i in range(SHUFFLES):
                null[i] += sum(v in NUMBERS for v in square_sums(rng.permutation(p)[:121]).values())
    print(f"U3c page squares: {obs} sums equal a 3301 number against {null.mean():.2f}; p {(null >= obs).mean():.4f}")
    for f in found:
        print(f"   {f}")


def t22_pages() -> dict[int, list[np.ndarray]]:
    """Return the runes of each unsolved page by segment."""
    pg = t3.pages()
    return {s: [np.array(t3.runes(p)) for x, p in pg if x == s] for s in lp.UNSOLVED}


def square_sums(r: np.ndarray) -> dict[str, int]:
    """Return the row, column and centred border sums of an 11 x 11 page."""
    v = t21.VALUES[r.reshape(11, 11)]
    out = {"top": v[0].sum(), "bottom": v[-1].sum(), "left": v[:, 0].sum(), "right": v[:, -1].sum()}
    for k in (3, 5, 7, 9):
        a = 5 - k // 2
        out[f"centred {k}x{k} border"] = sum(t21.border(v[a : a + k, a : a + k]))
    return {k: int(x) for k, x in out.items()}


def main() -> None:
    """Run the three tests."""
    rng = np.random.default_rng(3301)
    print(f"python {sys.version.split()[0]}; shuffles {SHUFFLES}; hit at ≥ {k1.HIT}")
    u1(rng)
    u2(rng)
    u3(rng)


if __name__ == "__main__":
    main()
