"""Roadmap #015.22–#015.29: the community's cheapest untested hypotheses (zero-key running sums, two-lag ciphertext
autokey, word sums as letters or bits, 5-bit repacking, doublets as message and positions, within-word lag echoes,
affine relations, per-column IoC), each against its committed shuffle; decryptions use round #008's hit rule.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.community_hypotheses.cheapest_untested_claims
"""

import re
import sys
from pathlib import Path

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys.loose_ends_as_instructions import is_prime
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

N = lp.N
SHUFFLES = 200
DRAWS = 10_000
ALPHA = 0.05
MIN_RUN = 12
MIN_SEG = 100  # segment 10 is a 9-rune fragment
WORDS = {w.strip().lower() for w in Path("/usr/share/dict/words").read_text().split() if 4 <= len(w.strip()) <= 8}


def seg_words() -> dict[int, list[list[int]]]:
    """Return the words of each unsolved segment long enough to test, keyed by segment."""
    segs = lp.segments()
    return {i: segs[i][0] for i in lp.UNSOLVED if sum(map(len, segs[i][0])) >= MIN_SEG}


def seg_stream(ws: list[list[int]]) -> np.ndarray:
    """Return the words of a segment flattened into one rune array."""
    return np.array([r for w in ws for r in w])


def page_streams() -> dict[int, list[np.ndarray]]:
    """Return the per-page rune arrays of each unsolved segment."""
    pg = t3.pages()
    return {s: [np.array(t3.runes(p)) for x, p in pg if x == s] for s in lp.UNSOLVED}


def held_out() -> tuple[lp.NGram, np.ndarray]:
    """Return the n-gram model of the solved text without segment 3, and segment 3 as held-out plain."""
    segs = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    return lp.NGram([x for n, x in enumerate(segs) if n != 3]), np.array(segs[3][: k1.HEAD])


def sum_decrypts(c: np.ndarray) -> np.ndarray:
    """Return every #015.22 decryption of c: ciphertext and plaintext running sums, 29 offsets, both signs."""
    out = []
    pre = np.r_[0, np.cumsum(c)[:-1]]
    for sign in (1, -1):
        offs = np.arange(N)[:, None]
        out.append((c[None, :] - sign * (pre[None, :] + offs)) % N)
        p = np.zeros((N, len(c)), int)
        acc = np.arange(N)
        for i, ci in enumerate(c):
            p[:, i] = (ci - sign * acc) % N
            acc = acc + p[:, i]
        out.append(p)
    return np.concatenate(out)


def t22(model: lp.NGram) -> None:
    """Test the zero-key running sum against its shuffle and a planted control under the given model."""
    m, plain = held_out()
    pre = np.r_[0, np.cumsum(plain)[:-1]]
    ctrl_c = (plain + pre + 5) % N
    acc, ctrl_p = 9, []
    for x in plain:
        ctrl_p.append((x + acc) % N)
        acc += x
    ctrl = min(m.score_batch(sum_decrypts(ctrl_c)).max(), m.score_batch(sum_decrypts(np.array(ctrl_p))).max())
    rng = np.random.default_rng(22)
    real, null, best = -99.0, -99.0, ""
    units = [(f"segment {i}", np.array(c)) for i, c, _ in d2.CIPHERS]
    units += [(f"segment {s} page {n}", p[: k1.HEAD]) for s, ps in page_streams().items() for n, p in enumerate(ps)]
    for name, c in units:
        if len(c) < 30:
            continue
        d = sum_decrypts(c)
        s = model.score_batch(d)
        if s.max() > real:
            real, best = float(s.max()), f"{name} :: {lp.latin(d[s.argmax()][:30])}"
        null = max(null, float(model.score_batch(sum_decrypts(np.array(dshuffle(c, rng=rng)))).max()))
    hit = real >= k1.HIT and real > null and ctrl >= k1.HIT
    print(
        f"T22 running sums ({len(units)} units, {58 * 2} decryptions each): control {ctrl:.3f}; real {real:.3f} ({best})"
    )
    print(f"   null max {null:.3f}; hit {hit}")


def two_lag(c: np.ndarray, *, sa: int, sb: int) -> dict[tuple[int, int], float]:
    """Return the IoC of the two-lag ciphertext autokey differences for every lag pair (a, b)."""
    out = {}
    for b in range(2, 31):
        for a in range(1, b):
            d = (c[b:] - sa * c[b - a : len(c) - a] - sb * c[: len(c) - b]) % N
            out[(a, b)] = lp.ioc(d)
    return out


def pooled(streams: list[np.ndarray], sa: int, sb: int) -> dict[tuple[int, int], float]:
    """Return the two-lag IoC per lag pair averaged over the given streams."""
    per = [two_lag(s, sa=sa, sb=sb) for s in streams]
    return {k: float(np.mean([d[k] for d in per])) for k in per[0]}


def t23() -> None:
    """Test the two-lag ciphertext autokey on the unsolved streams against its planted control."""
    _, plain = held_out()
    c = list(plain[:7])
    for x in plain[7:]:
        c.append((x + c[-3] + c[-7]) % N)
    ctrl = two_lag(np.array(c), sa=1, sb=1)[(3, 7)]
    streams = [seg_stream(ws) for ws in seg_words().values()]
    rng = np.random.default_rng(23)
    worst = []
    for sa in (1, -1):
        for sb in (1, -1):
            real = pooled(streams=streams, sa=sa, sb=sb)
            null = [
                max(pooled(streams=[rng.permutation(s) for s in streams], sa=sa, sb=sb).values())
                for _ in range(SHUFFLES)
            ]
            k, v = max(real.items(), key=lambda kv: kv[1])
            worst.append((v, max(null), sa, sb, k))
    print(f"T23 two-lag ciphertext autokey: planted (3, 7) control IoC {ctrl:.3f} (plaintext-like is about 1.7)")
    for v, nmax, sa, sb, k in worst:
        print(f"   signs {sa:+d}{sb:+d}: best lags {k} IoC {v:.4f}; shuffle max {nmax:.4f}; pass {v > nmax}")


def bits_text(bits: np.ndarray, *, width: int) -> list[str]:
    """Return the ASCII strings of bits cut into width-bit codes at every offset and in both bit orders."""
    out = []
    for off in range(width):
        b = bits[off : off + (len(bits) - off) // width * width].reshape(-1, width)
        for w in (2 ** np.arange(width - 1, -1, -1), 2 ** np.arange(width)):
            out.append("".join(chr(x) for x in b @ w))
    return out


def word_run(texts: list[str]) -> tuple[int, str]:
    """Return the longest printable run holding a dictionary word of 4+ letters."""
    best = (0, "")
    for t in texts:
        for run in re.findall(rf"[ -~]{{{MIN_RUN},}}", t):
            low = run.lower()
            if len(run) > best[0] and any(low[i : i + n] in WORDS for n in range(4, 9) for i in range(len(low))):
                best = (len(run), run)
    return best


def as_bits(x: np.ndarray, *, width: int) -> np.ndarray:
    """Return the integers of x as one flat array of their bits, most significant first."""
    return ((x[:, None] >> np.arange(width - 1, -1, -1)) & 1).ravel()


def t24_t25(model: lp.NGram) -> None:
    """Score word sums read as letters or as bits against permuted-sum nulls."""
    rng = np.random.default_rng(24)
    ws = seg_words()
    sums = {s: np.array([int(t3.VALUES[w].sum()) for w in v]) for s, v in ws.items()}
    real = max(model.score(v % N) for v in sums.values())
    null = max(max(model.score(rng.permutation(v) % N) for v in sums.values()) for _ in range(1000))
    print(f"T24 word sums mod 29 as runes: real best {real:.3f}; word-order shuffle max {null:.3f}")
    for label, f in (
        ("prime bit", lambda v: np.array([int(is_prime(int(x))) for x in v])),
        ("parity", lambda v: v % 2),
    ):
        bits = {s: f(v) for s, v in sums.items()}
        real = max(
            (word_run([t for w in (5, 7, 8) for t in bits_text(b, width=w)]) for b in bits.values()), default=(0, "")
        )
        null = max(
            word_run([t for w in (5, 7, 8) for t in bits_text(rng.permutation(b), width=w)])[0]
            for _ in range(1000)
            for b in bits.values()
        )
        print(f"   word {label}: longest printable word run {real[0]} ({real[1]!r}); shuffle max {null}")
    streams = {s: seg_stream(v) for s, v in ws.items()}
    real = max(word_run([t for w in (7, 8) for t in bits_text(as_bits(c, width=5), width=w)]) for c in streams.values())
    null = max(
        word_run([t for w in (7, 8) for t in bits_text(as_bits(rng.permutation(c), width=5), width=w)])[0]
        for _ in range(1000)
        for c in streams.values()
    )
    print(f"T25 5-bit repacking: longest printable word run {real[0]} ({real[1]!r}); shuffle max {null}")


def t26(model: lp.NGram) -> None:
    """Test the doublets read as message and as positions against shuffles."""
    rng = np.random.default_rng(26)
    dbl, pos, straddle, pairs, cross = [], [], 0, 0, 0
    for s, ws in seg_words().items():
        c = seg_stream(ws)
        ends = set(np.cumsum([len(w) for w in ws]) - 1)
        for i in range(len(c) - 1):
            pairs += 1
            cross += i in ends
            if c[i] == c[i + 1]:
                dbl.append(int(c[i]))
                pos.append((s, i + 1, len(c)))
                straddle += i in ends
    obs = model.score(dbl)
    allc = np.concatenate([seg_stream(ws) for ws in seg_words().values()])
    null = np.array([model.score(rng.choice(allc, len(dbl))) for _ in range(DRAWS)])
    print(f"T26 doublets: {len(dbl)}; read in order {lp.latin(dbl)}")
    print(f"   trigram {obs:.3f} against random draws {null.mean():.3f}, p {(null >= obs).mean():.4f}")
    fib = {1, 2}
    while max(fib) < 20_000:
        a, b = sorted(fib)[-2:]
        fib.add(a + b)
    for name, member in (("prime", lambda i: is_prime(i)), ("Fibonacci", lambda i: i in fib)):
        o = sum(member(i) for _, i, _ in pos)
        nul = np.array([sum(member(int(rng.integers(1, n))) for _, _, n in pos) for _ in range(2000)])
        print(
            f"   positions at {name} indices: {o} against {nul.mean():.1f}; p (two-sided) {2 * min((nul >= o).mean(), (nul <= o).mean()):.4f}"
        )
    p0 = cross / pairs
    nul = rng.binomial(len(dbl), p0, DRAWS)
    print(
        f"   doublets straddling a word divider: {straddle}/{len(dbl)} against {p0:.3f} of all pairs; "
        f"p (two-sided) {2 * min((nul >= straddle).mean(), (nul <= straddle).mean()):.4f}"
    )
    pl = np.concatenate([np.array([r for w in ws for r in w]) for ws in lp.plain_segments()])
    eng = np.bincount(pl[:-1][pl[:-1] == pl[1:]], minlength=N) + 0.5
    eng = eng / eng.sum()
    uni = np.bincount(allc, minlength=N) / len(allc)
    o = np.bincount(dbl, minlength=N)
    for name, q in (("solved-plaintext doublets", eng), ("unsolved unigrams", uni)):
        chi = ((o - len(dbl) * q) ** 2 / (len(dbl) * q)).sum()
        sims = rng.multinomial(len(dbl), q, DRAWS)
        nul = ((sims - len(dbl) * q) ** 2 / (len(dbl) * q)).sum(1)
        print(f"   doublet runes against {name}: chi-square {chi:.1f}, Monte Carlo p {(nul >= chi).mean():.4f}")


def within_rate(ws: list[list[int]], *, d: int) -> float:
    """Return the share of within-word rune pairs at lag d that match."""
    m = n = 0
    for w in ws:
        if len(w) > d:
            a = np.array(w)
            m += int((a[d:] == a[:-d]).sum())
            n += len(w) - d
    return m / n


def t27() -> None:
    """Test within-word lag matches at lags 1 to 10, Bonferroni-corrected, on split halves."""
    rng = np.random.default_rng(27)
    allw = [w for ws in seg_words().values() for w in ws]
    half = len(allw) // 2
    print(f"T27 within-word lag matches (Bonferroni over 10 lags: p < {ALPHA / 10})")
    for d in range(1, 11):
        row = []
        for ws in (allw[:half], allw[half:]):
            obs = within_rate(ws, d=d)
            nul = np.array([within_rate([list(rng.permutation(w)) for w in ws], d=d) for _ in range(1000)])
            row.append((obs, nul.mean(), min(1.0, 2 * min((nul >= obs).mean(), (nul <= obs).mean()))))
        both = all(p < ALPHA / 10 for *_, p in row)
        cells = "; ".join(f"{o:.4f} against {m:.4f} (p {p:.3f})" for o, m, p in row)
        print(f"   lag {d:2d}: {cells}; both halves pass {both}")


def affine_counts(c: np.ndarray) -> np.ndarray:
    """Return counts[d-1, a-1, b] of c(i+d) = a c(i) + b mod 29 for d 1-30."""
    x = np.arange(N)
    idx = (np.arange(1, N)[:, None, None] * x[None, None, :] + x[None, :, None]) % N
    out = np.empty((30, N - 1, N), int)
    for d in range(1, 31):
        j = np.zeros((N, N), int)
        np.add.at(j, (c[:-d], c[d:]), 1)
        out[d - 1] = j[x[None, None, :], idx].sum(-1)
    return out


def t28() -> None:
    """Count affine relations between runes at each lag and compare the maximum with shuffles."""
    rng = np.random.default_rng(28)
    streams = [seg_stream(ws) for ws in seg_words().values()]
    real = np.sum([affine_counts(s) for s in streams], axis=0)
    null = np.array([sum(affine_counts(rng.permutation(s)) for s in streams) for _ in range(SHUFFLES)])
    d, a, b = np.unravel_index(real.argmax(), real.shape)
    h11 = real[5, 26, 24]
    print(
        f"T28 affine relations ({real.size}): best c(i+{d + 1}) = {a + 1} c(i) + {b} with {real.max()} "
        f"(expected {real.mean():.1f}); shuffle max of max {null.max(axis=(1, 2, 3)).max()}; "
        f"pass {real.max() > null.max(axis=(1, 2, 3)).max()}"
    )
    print(
        f"   H11, c(i+6) = 27 c(i) + 24: {h11}; shuffle mean {null[:, 5, 26, 24].mean():.1f}, p {(null[:, 5, 26, 24] >= h11).mean():.3f}"
    )


def col_max(c: np.ndarray) -> np.ndarray:
    """Return the largest column IoC for each period from 2 to 60."""
    return np.array([max(lp.ioc(c[j::p]) for j in range(p)) for p in range(2, 61)])


def t29_stat(c: np.ndarray, *, rng: np.random.Generator) -> tuple[float, float]:
    """Return the real maximum column-IoC z and its shuffle p value for one stream."""
    real = col_max(c)
    null = np.array([col_max(rng.permutation(c)) for _ in range(SHUFFLES)])
    mu, sd = null.mean(0), null.std(0)
    z = ((null - mu) / sd).max(1)
    zr = float(((real - mu) / sd).max())
    return zr, float((z >= zr).mean())


def t29() -> None:
    """Run the per-column IoC test on a planted control and on the unsolved streams."""
    rng = np.random.default_rng(29)
    _, plain = held_out()
    ctrl = rng.integers(0, N, 1300)
    ctrl[::13] = np.resize(plain, len(ctrl[::13]))
    zc, pc = t29_stat(ctrl, rng=rng)
    print(
        f"T29 per-column IoC, periods 2-60 (Bonferroni over 9 segments: p < {ALPHA / 9:.4f}); control z {zc:.1f}, p {pc:.3f}"
    )
    for s, ws in seg_words().items():
        zr, p = t29_stat(seg_stream(ws), rng=rng)
        print(f"   segment {s}: max z {zr:.2f}, p {p:.3f}, pass {p < ALPHA / 9}")


def main() -> None:
    """Run tests T22 to T29 under the shared language model and print each result."""
    print(
        f"python {sys.version.split()[0]}; unsolved segments {lp.UNSOLVED}; hit at ≥ {k1.HIT}; dictionary {len(WORDS)}"
    )
    model = d2.MODEL
    t22(model)
    t23()
    t24_t25(model)
    t26(model)
    t27()
    t28()
    t29()


if __name__ == "__main__":
    main()
