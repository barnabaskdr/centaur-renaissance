"""Roadmap #015.3-#015.6: numbers built into the text. Solved sentences' prime sums against rebuilt sentences; unsolved
segment counts; unsolved line, sentence and page sums against shuffles; page top-row and left-column sums against
the hint image's 563 x 569.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.prime_numerology.solved_sentence_primes
"""

import re
import sys

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes as latin_runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys.loose_ends_as_instructions import is_prime as isprime

SHUFFLES = 10_000
VALUES = np.array(lp.primes(lp.N))
TRANSLATION = lp.TRANSLATION


def pages() -> list[tuple[int, str]]:
    """Return (segment, page text) for every page, in transcription order; '$' ends a segment and '%' a page."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    body = text[text.index("\n\n", text.index("Page")) :]
    out = []
    for s, seg in enumerate(body.split("$")[:-1]):
        out += [(s, p) for p in seg.split("%")]
    return [(s, p) for s, p in out if any(c in lp.IDX for c in p)]


def runes(t: str) -> list[int]:
    """Return the rune indices of a text."""
    return [lp.IDX[c] for c in t if c in lp.IDX]


def plain(seg: int, r: list[int]) -> list[int]:
    """Decrypt a segment runes under its known key."""
    m = lp.KNOWN[seg]
    return r if m.name == "plain" else [(28 + m.shift - c) % lp.N for c in r]


def gsum(r: list[int]) -> int:
    """Return the Gematria sum of runes."""
    return int(VALUES[r].sum())


def prime_share(sums: list[int]) -> float:
    """Return the share of prime sums."""
    return float(np.mean([isprime(x) for x in sums]))


def t3(pg: list[tuple[int, str]], rng: np.random.Generator) -> None:
    """Test whether solved sentence sums are prime more often than rebuilt sentences."""
    sents = []
    for s in lp.SOLVED_PLAIN:
        text = "".join(p for x, p in pg if x == s)
        for sent in text.split("."):
            ws = [plain(seg=s, r=runes(w)) for w in re.split(r"[-&/,;:\"\s]+", sent)]
            ws = [w for w in ws if w]
            if ws:
                sents.append(ws)
    obs = prime_share([gsum([r for w in ws for r in w]) for ws in sents])
    words = [w for ws in sents for w in ws]
    cuts = np.cumsum([len(ws) for ws in sents])[:-1]
    sums = np.array([gsum(w) for w in words])
    null = []
    for _ in range(SHUFFLES):
        null.append(prime_share([int(x.sum()) for x in np.split(rng.permutation(sums), cuts)]))
    null = np.array(null)
    print(
        f"T3: {len(sents)} solved sentences (plain and Atbash segments); prime sums {obs:.3f}; "
        f"word-shuffle null mean {null.mean():.3f}, sd {null.std():.3f}; one-sided p {(null >= obs).mean():.4f}"
    )


def t4(pg: list[tuple[int, str]]) -> None:
    """List the unsolved segment counts and mark the primes."""
    print("T4: unsolved segment counts (P marks a prime)")
    for s in lp.UNSOLVED:
        text = "".join(p for x, p in pg if x == s)
        n = {
            "runes": len(runes(text)),
            "words": len([w for w in re.split(r"[-.&/,;:\"\s%]+", text) if runes(w)]),
            "lines": len([ln for ln in text.split("/") if runes(ln)]),
            "pages": sum(1 for x, _ in pg if x == s),
            "sum": gsum(runes(text)),
        }
        print("   segment " + str(s) + ": " + ", ".join(f"{k} {v}{' P' if isprime(v) else ''}" for k, v in n.items()))


def t5(pg: list[tuple[int, str]], *, rng: np.random.Generator) -> None:
    """Test line, sentence and page sums of the unsolved ciphertext against shuffles."""
    units = {"line": [], "sentence": [], "page": []}
    for s in lp.UNSOLVED:
        text = "".join(p for x, p in pg if x == s)
        units["line"] += [(s, runes(x)) for x in text.split("/")]
        units["sentence"] += [(s, runes(x)) for x in text.split(".")]
        units["page"] += [(s, runes(p)) for x, p in pg if x == s]
    for name, us in units.items():
        us = [(s, r) for s, r in us if r]
        obs_p = prime_share([gsum(r) for _, r in us])
        obs_29 = float(np.mean([gsum(r) % lp.N == 0 for _, r in us]))
        seg_runes = {s: np.array([x for t, r in us if t == s for x in r]) for s in lp.UNSOLVED}
        null_p, null_29 = [], []
        for _ in range(SHUFFLES // 10):
            perm = {s: rng.permutation(v) for s, v in seg_runes.items() if len(v)}
            pos = dict.fromkeys(perm, 0)
            sums = []
            for s, r in us:
                sums.append(int(VALUES[perm[s][pos[s] : pos[s] + len(r)]].sum()))
                pos[s] += len(r)
            null_p.append(prime_share(sums))
            null_29.append(float(np.mean([x % lp.N == 0 for x in sums])))
        null_p, null_29 = np.array(null_p), np.array(null_29)
        print(
            f"T5 {name}s ({len(us)}): prime {obs_p:.3f} against {null_p.mean():.3f} (p {(null_p >= obs_p).mean():.3f}); "
            f"multiple of 29 {obs_29:.3f} against {null_29.mean():.3f} (p {(null_29 >= obs_29).mean():.3f})"
        )


def t6(pg: list[tuple[int, str]]) -> None:
    """Print each page top-row and left-column sums and mark 563 and 569."""
    print("T6: page index, segment, top-row and left-column Gematria sums; pages hitting 563 or 569 are marked")
    for i, (s, p) in enumerate(pg):
        lines = [runes(x) for x in p.split("/")]
        lines = [x for x in lines if x]
        top, left = gsum(lines[0]), gsum([x[0] for x in lines])
        mark = " <- 563/569" if {top, left} & {563, 569} else ""
        print(f"   page {i} (segment {s}): top row {top}, left column {left}{mark}")


def main() -> None:
    """Run T3 to T6."""
    rng = np.random.default_rng(3301)
    pg = pages()
    print(f"python {sys.version.split()[0]}; pages {len(pg)}; shuffles {SHUFFLES}")
    t3(pg=pg, rng=rng)
    t4(pg=pg)
    t5(pg=pg, rng=rng)
    t6(pg=pg)
    t3b(rng=rng)


def t3b(rng: np.random.Generator) -> None:
    """Repeat #015.3 on the translation's numbered lines, every solved section, transliterated by markerrune."""
    lines = re.findall(r"^(\d+)\.(\d+)\.\d+\.\d+\s+(.+)$", TRANSLATION.read_text(encoding="utf-8"), flags=re.M)
    by = {}
    for a, b, text in lines:
        ws = [latin_runes(w) for w in re.findall(r"[A-Z]+", text.upper())]
        if ws:
            by.setdefault(f"{a}.{b}", []).append([int(VALUES[w].sum()) for w in ws])
    rows = [s for v in by.values() for s in v]
    obs = prime_share([sum(s) for s in rows])
    flat = np.array([x for s in rows for x in s])
    cuts = np.cumsum([len(s) for s in rows])[:-1]
    null = np.array(
        [prime_share([int(x.sum()) for x in np.split(rng.permutation(flat), cuts)]) for _ in range(SHUFFLES)]
    )
    print(
        f"T3b: {len(rows)} translation lines in {len(by)} sections; prime sums {obs:.3f}; null {null.mean():.3f} "
        f"(sd {null.std():.3f}); one-sided p {(null >= obs).mean():.4f}"
    )
    for k, v in by.items():
        print(f"   section {k}: {len(v)} lines, prime {prime_share([sum(s) for s in v]):.2f}")


if __name__ == "__main__":
    main()
