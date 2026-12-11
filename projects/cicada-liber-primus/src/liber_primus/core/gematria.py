"""Shared Liber Primus helpers: Gematria Primus, transcription parsing, cipher family and rune n-gram scoring."""

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[3]
RESULTS = HERE / "out"
WORK = HERE / "work"
RAW = HERE / "dl" / "raw"
GLYPHS = RESULTS / "d1_glyphs.npz"
IDDQD = RAW / "iddqd" / "liber-primus__transcription--master" / "liber-primus__transcription--master.txt"
SCREAM = RAW / "cicada3301" / "liber_primus.md"
TRANSLATION = RAW / "iddqd" / "liber-primus__translation" / "liber-primus__translation.txt"

RUNES = "ᚠᚢᚦᚩᚱᚳᚷᚹᚻᚾᛁᛄᛇᛈᛉᛋᛏᛒᛖᛗᛚᛝᛟᛞᚪᚫᚣᛡᛠ"
LATIN: list[str] = [
    "F",
    "U",
    "TH",
    "O",
    "R",
    "C",
    "G",
    "W",
    "H",
    "N",
    "I",
    "J",
    "EO",
    "P",
    "X",
    "S",
    "T",
    "B",
    "E",
    "M",
    "L",
    "NG",
    "OE",
    "D",
    "A",
    "AE",
    "Y",
    "IA",
    "EA",
]
IDX = {r: i for i, r in enumerate(RUNES)}
N = 29
F = 0


@dataclass(frozen=True, slots=True)
class Method:
    name: str
    shift: int = 0
    key: str = ""


# iddqd keys file: segment -> method; segments 7-15 carry "-" (unsolved).
KNOWN = {
    0: Method(name="atbash", shift=0),
    1: Method(name="vig", key="DIVINITY"),
    2: Method(name="plain"),
    3: Method(name="atbash", shift=3),
    4: Method(name="plain"),
    5: Method(name="vig", key="FIRFUMFERENFE"),
    6: Method(name="plain"),
    16: Method(name="totient"),
    17: Method(name="plain"),
}
UNSOLVED = list(range(7, 16))
SOLVED_PLAIN = (0, 2, 3, 4, 6, 17)


def must(m: re.Match[str] | None) -> re.Match[str]:
    """Return a match the caller's input guarantees, failing loudly when it is absent."""
    if m is None:
        raise ValueError("expected a regex match")
    return m


def segments():
    """iddqd master: '$' ends a segment, '%' a page; '-', '.' and punctuation split words; returns [(words, pages)]."""
    text = IDDQD.read_text(encoding="utf-8")
    body = text[text.index("\n\n", text.index("Page")) :]
    out = []
    for seg in body.split("$")[:-1]:
        pages = seg.count("%")
        words = [[IDX[c] for c in w if c in IDX] for w in re.split(r"[-.&%§,;:\"]+", seg.replace("/", ""))]
        out.append(([w for w in words if w], pages))
    return out


def plain_segments():
    """Word lists of the plain and Atbash segments as plaintext; iddqd holds the Atbash ones (0, 3) enciphered."""
    segs = segments()
    out = []
    for i in SOLVED_PLAIN:
        m, words = KNOWN[i], segs[i][0]
        out.append(words if m.name == "plain" else [[(28 + m.shift - c) % N for c in w] for w in words])
    return out


def scream_stream():
    """scream314 liber_primus.md: runes in indented code blocks, words split by '•'; returns flat rune list."""
    out = []
    for line in SCREAM.read_text(encoding="utf-8").splitlines():
        if line.startswith("    "):
            out.extend(IDX[c] for c in line if c in IDX)
    return out


def latin(runes):
    """Return the Latin transliteration of a rune index sequence."""
    return "".join(LATIN[r] for r in runes)


def norm_english(word):
    """Normalise an English word to the Gematria Primus spelling (QU to CW, K to C, ING to NG and so on)."""
    w = re.sub(r"[^A-Z]", "", word.upper())
    for a, b in (("QU", "CW"), ("K", "C"), ("V", "U"), ("Z", "S"), ("Q", "C"), ("IO", "IA"), ("ING", "NG")):
        w = w.replace(a, b)
    return w


def norm_rune_word(runes):
    """Normalise a rune word to the same spelling as norm_english."""
    return latin(runes).replace("IO", "IA").replace("ING", "NG")


def primes(n):
    """Return the first n primes."""
    out, k = [], 2
    while len(out) < n:
        if all(k % p for p in out if p * p <= k):
            out.append(k)
        k += 1
    return out


def phi(n):
    """Return Euler totient of n."""
    r, m, p = n, n, 2
    while p * p <= m:
        if m % p == 0:
            while m % p == 0:
                m //= p
            r -= r // p
        p += 1
    if m > 1:
        r -= r // m
    return r


def decrypt(cipher, *, sign, shift, key, interrupt):
    """plain = sign*c + shift - key[j] mod 29; j advances on every rune except interrupter positions (left as is)."""
    out, j = [], 0
    for i, c in enumerate(cipher):
        if i in interrupt:
            out.append(c)
            continue
        k = key[j % len(key)] if key is not None and len(key) else 0
        out.append((sign * c + shift - k) % N)
        j += 1
    return out


def beam_decrypt(cipher, *, sign, shift, key, model, width):
    """Choose interrupter positions (cipher F kept as plaintext F, key not advanced) by beam search under the model."""
    beams = {(0, -1, -1): (0.0, ())}
    for c in cipher:
        nxt = {}
        for (j, a, b), (s, path) in beams.items():
            opts = [((sign * c + shift - key[j % len(key)]) % N, j + 1)]
            if c == F:
                opts.append((F, j))
            for p, j2 in opts:
                inc = model.lt[a, b, p] if a >= 0 else model.lu[p]
                cand = (s + float(inc), (*path, (p, j2 == j)))
                st = (j2, b, p)
                if st not in nxt or nxt[st][0] < cand[0]:
                    nxt[st] = cand
        beams = dict(sorted(nxt.items(), key=lambda kv: -kv[1][0])[:width])
    best = max(beams.values(), key=lambda v: v[0])
    return [p for p, _ in best[1]], {i for i, (_, skipped) in enumerate(best[1]) if skipped}


def key_stream(cipher_len, *, kind, offset=0):
    """Return the totient-of-primes key stream of the given length from an offset."""
    if kind == "totient":
        return [phi(p) for p in primes(cipher_len + offset + 1)][offset:]
    raise ValueError(kind)


class NGram:
    """Interpolated rune trigram model with add-k smoothing; scores are mean log2-probability per rune."""

    def __init__(self, streams, *, k=0.1, lam=(0.6, 0.3, 0.1)):
        u = np.full(N, k)
        b = np.full((N, N), k)
        t = np.full((N, N, N), k)
        for s in streams:
            for i, c in enumerate(s):
                u[c] += 1
                if i >= 1:
                    b[s[i - 1], c] += 1
                if i >= 2:
                    t[s[i - 2], s[i - 1], c] += 1
        u /= u.sum()
        b /= b.sum(axis=1, keepdims=True)
        t /= t.sum(axis=2, keepdims=True)
        self.lu = np.log2(u)
        p = lam[0] * t + lam[1] * b[None, :, :] + lam[2] * u[None, None, :]
        self.lt = np.log2(p)

    def score(self, s):
        """Return the mean trigram log-probability of a rune sequence, or the unigram one if under three runes."""
        s = np.asarray(s)
        if len(s) < 3:
            return float(self.lu[s].mean())
        return float(self.lt[s[:-2], s[1:-1], s[2:]].mean())

    def score_batch(self, arr):
        """arr: (m, n) int array of candidate plaintexts; returns (m,) mean log2-prob."""
        return self.lt[arr[:, :-2], arr[:, 1:-1], arr[:, 2:]].mean(axis=1)


def ioc(s):
    """Return the index of coincidence of a rune sequence, scaled by 29."""
    c = np.bincount(np.asarray(s), minlength=N)
    n = c.sum()
    return float((c * (c - 1)).sum() / (n * (n - 1)) * N)


LOG = math.log2
