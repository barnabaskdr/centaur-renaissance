"""Roadmap #017.1–#017.10: more community rows (key restarts at markers, one method per page, a conditional F rule,
deterministic ciphers without doublet avoidance, rune groups as numbers, GP sums as a book code, fake word dividers,
acrostics, the page-56 hash as a hash of a page) and the 2016 sentence read as walking directions on page 48.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.community_hypotheses.marker_restarts_and_rules
"""

import hashlib
import re
import sys

import numpy as np
from scipy.stats import chi2, chi2_contingency

from liber_primus.core import gematria as lp
from liber_primus.keysearch.grid_and_square_ciphers import page_square_row_column_key as t21
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

N = lp.N
SHUFFLES = 1000
SIMS = 200
OBSERVED = 0.0066
DWH = "36367763ab73783c7af284446c59466b4cd653239a311cb7116d4618dee09a8425893dc7500b464fdaf1672d7bef5e891c6e2274568926a49fb4f45132c2a8b4"
RUNE_I, RUNE_M = lp.LATIN.index("I"), lp.LATIN.index("M")


def stream() -> dict[str, np.ndarray]:
    """Return the unsolved runes with segment, page, word, sentence and line starts, from the transcription's marks."""
    runes, seg, page, word, sent, line = [], [], [], [], [], []
    for n, (s, text) in enumerate(t3.pages()):
        if s not in lp.UNSOLVED or s == 10:
            continue
        flags = {"word": True, "sent": True, "line": True, "page": True}
        for ch in text:
            if ch in lp.IDX:
                runes.append(lp.IDX[ch])
                seg.append(s)
                page.append(n)
                word.append(flags["word"])
                sent.append(flags["sent"])
                line.append(flags["line"])
                flags = dict.fromkeys(flags, False)
            elif ch in "-&§":
                flags["word"] = True
            elif ch == ".":
                flags["word"] = flags["sent"] = True
            elif ch == "/":
                flags["line"] = True
    out = {"runes": runes, "seg": seg, "page": page, "word": word, "sent": sent, "line": line}
    out = {k: np.array(v) for k, v in out.items()}
    out["page_start"] = np.r_[True, out["page"][1:] != out["page"][:-1]]
    return out


def v1(st: dict[str, np.ndarray], rng: np.random.Generator) -> None:
    """Test whether the key restarts at sentence, word, line or page markers."""
    c = st["runes"]
    sets = {
        "sentence starts": np.nonzero(st["sent"])[0],
        "word starts": np.nonzero(st["word"])[0],
        "line starts": np.nonzero(st["line"])[0],
        "page starts": np.nonzero(st["page_start"])[0],
        "after each I": np.nonzero(c == RUNE_I)[0] + 1,
        "after each M": np.nonzero(c == RUNE_M)[0] + 1,
    }
    alpha = 0.05 / 60
    print(f"V1 key restarts: IoC of the k-th rune after each marker against random sets (pass at p < {alpha:.5f})")
    for name, pos in sets.items():
        pos = pos[pos < len(c) - 10]
        row = []
        for k in range(10):
            obs = lp.ioc(c[pos + k])
            null = np.array([lp.ioc(c[rng.choice(len(c) - 10, len(pos), replace=False) + k]) for _ in range(SHUFFLES)])
            p = ((null >= obs).sum() + 1) / (SHUFFLES + 1)
            row.append(f"{obs:.3f}{'*' if p < alpha else ''}")
        print(f"   {name} ({len(pos)}): offsets 0-9 IoC {' '.join(row)}")


def v2(st: dict[str, np.ndarray], rng: np.random.Generator) -> None:
    """Test one cipher method per page by per-page doublet and F rates."""
    c, page = st["runes"], st["page"]
    pages = sorted(set(page))
    dbl = np.array([int((c[page == p][1:] == c[page == p][:-1]).sum()) for p in pages])
    pairs = np.array([int((page == p).sum()) - 1 for p in pages])
    fs = np.array([int((c[page == p] == lp.F).sum()) for p in pages])
    n = pairs + 1
    alpha = 0.05 / (3 * len(pages))
    for name, k, m in (("doublets", dbl, pairs), ("F", fs, n)):
        rate = k.sum() / m.sum()
        sims = rng.binomial(m[None, :], rate, (SHUFFLES, len(pages)))
        lo, hi = (sims <= k).mean(0), (sims >= k).mean(0)
        p = np.minimum(1, 2 * np.minimum(lo, hi))
        stat = ((k - m * rate) ** 2 / (m * rate)).sum()
        print(
            f"V2 {name} per page: pooled rate {rate:.4f}; dispersion chi-square {stat:.1f} on {len(pages) - 1} df "
            f"(p {chi2.sf(stat, len(pages) - 1):.3f}); pages beyond Bonferroni {[pages[i] for i in np.nonzero(p < alpha)[0]]}"
        )
    obs = np.array([lp.ioc(c[page == p]) for p in pages])
    null = []
    for _ in range(SHUFFLES):
        sh = rng.permutation(c)
        null.append([lp.ioc(sh[page == p]) for p in pages])
    null = np.array(null)
    p = np.minimum(1, 2 * np.minimum((null >= obs).mean(0), (null <= obs).mean(0)))
    print(
        f"V2 unigram IoC per page: range {obs.min():.3f}-{obs.max():.3f}; pages beyond Bonferroni "
        f"{[pages[i] for i in np.nonzero(p < alpha)[0]]}"
    )


def v3(st: dict[str, np.ndarray]) -> None:
    """Test the conditional F rule: the F share after each preceding rune, excluding F after F."""
    c = st["runes"]
    prev, cur = c[:-1], c[1:] == lp.F
    keep = prev != lp.F  # F after F is a doublet, which the cipher suppresses for every rune
    table = np.array(
        [[int(((prev == r) & cur & keep).sum()), int(((prev == r) & ~cur & keep).sum())] for r in range(1, N)]
    )
    stat, p, dof, _ = chi2_contingency(table)
    print(f"V3 F share by preceding rune: chi-square {stat:.1f} on {dof} df, p {p:.3f}")
    wpos = np.zeros(len(c), int)
    for i in range(1, len(c)):
        wpos[i] = 0 if st["word"][i] else wpos[i - 1] + 1
    wpos = np.minimum(wpos, 4)
    table = np.array(
        [[int(((wpos == k) & (c == lp.F)).sum()), int(((wpos == k) & (c != lp.F)).sum())] for k in range(5)]
    )
    stat, p, dof, _ = chi2_contingency(table)
    shares = np.round(table[:, 0] / table.sum(1), 4)
    print(f"V3 F share by position in word (0-3, 4+): {shares}; chi-square {stat:.1f} on {dof} df, p {p:.3f}")


def doublet_share(c: np.ndarray) -> float:
    """Return the share of adjacent equal rune pairs."""
    return float((c[1:] == c[:-1]).mean())


def random_invertible(k: int, *, rng: np.random.Generator) -> np.ndarray:
    """Return a random k by k matrix mod N with non-zero determinant mod N."""
    while True:
        m = rng.integers(0, N, (k, k))
        if round(np.linalg.det(m)) % N:
            return m


def bifid(p: np.ndarray, *, period: int, rng: np.random.Generator) -> np.ndarray:
    """Encipher p with a bifid cipher on a random 6 by 6 grid at the given period."""
    grid = rng.permutation(36)  # bifid needs a square grid; a 5 x 6 one cannot pair coordinates back into cells
    pos = np.argsort(grid)
    r, col = pos[p] // 6, pos[p] % 6
    out = []
    for i in range(0, len(p) - period + 1, period):
        seq = np.r_[r[i : i + period], col[i : i + period]]
        out += [grid[seq[2 * j] * 6 + seq[2 * j + 1]] for j in range(period)]
    return np.array(out)


def rotors(p: np.ndarray, *, n: int, rng: np.random.Generator) -> np.ndarray:
    """Encipher p with n odometer-stepped random rotors."""
    wires = [rng.permutation(N) for _ in range(n)]
    out = []
    for i, x in enumerate(p):
        steps = [(i // N**j) % N for j in range(n)]
        for w, s in zip(wires, steps, strict=True):
            x = (w[(x + s) % N] - s) % N
        out.append(x)
    return np.array(out)


def v4(rng: np.random.Generator) -> None:
    """Simulate deterministic cipher families on the solved plaintext and check their doublet shares."""
    plain = np.concatenate([np.array([r for w in ws for r in w]) for ws in lp.plain_segments()])
    fams = {
        "3-tap plaintext convolution": lambda: (
            lambda a: (a[0] * plain[2:] + a[1] * plain[1:-1] + a[2] * plain[:-2]) % N
        )(np.r_[rng.integers(1, N), rng.integers(0, N, 2)]),
        "Hill 3x3": lambda: (plain[: len(plain) // 3 * 3].reshape(-1, 3) @ random_invertible(3, rng=rng).T % N).ravel(),
        "Hill 4x4": lambda: (plain[: len(plain) // 4 * 4].reshape(-1, 4) @ random_invertible(4, rng=rng).T % N).ravel(),
        "bifid 6x6, periods 5-15": lambda: bifid(p=plain, period=int(rng.integers(5, 16)), rng=rng),
        "1 rotor": lambda: rotors(p=plain, n=1, rng=rng),
        "3 rotors": lambda: rotors(p=plain, n=3, rng=rng),
    }
    print(
        f"V4 doublet share of deterministic ciphers on the solved plaintext ({SIMS} simulations; observed {OBSERVED})"
    )
    for name, f in fams.items():
        d = np.array([doublet_share(f()) for _ in range(SIMS)])
        print(
            f"   {name}: mean {d.mean():.4f}, sd {d.std():.4f}, min {d.min():.4f}; bounded {d.min() > OBSERVED + d.std()}"
        )


def v5(st: dict[str, np.ndarray], *, rng: np.random.Generator) -> None:
    """Test rune groups read as numbers by their shares and compare with shuffles."""
    c = st["runes"]

    def shares(x: np.ndarray) -> list[float]:
        out = []
        for f in range(2):
            v = x[f : f + (len(x) - f) // 2 * 2].reshape(-1, 2) @ [N, 1]
            out.append(float(((v >= 32) & (v <= 126)).mean()))
        for f in range(3):
            v = x[f : f + (len(x) - f) // 3 * 3].reshape(-1, 3) @ [N * N, N, 1]
            out.append(float((v <= 255).mean()))
        return out

    obs = np.array(shares(c))
    null = np.array([shares(rng.permutation(c)) for _ in range(SHUFFLES)])
    p = (null >= obs).mean(0)
    print(f"V5 pairs printable (frames 0, 1) and triples under 256 (frames 0-2): {np.round(obs, 4)}; upper p {p}")


def v6(rng: np.random.Generator) -> None:
    """Score the GP sums as a book code against the language model with shuffled nulls."""
    solved = [w for ws in lp.plain_segments() for w in ws]
    words = {s: ws for s, ws in enumerate(lp.segments()) if s in lp.UNSOLVED and s != 10}
    model = d2.MODEL
    best = {"mod": -99.0, "direct": -99.0}
    null = {"mod": -99.0, "direct": -99.0}
    for _s, (ws, _) in words.items():
        sums = np.array([t3.gsum(w) for w in ws])
        for kind in best:
            for target, arr in (("real", sums), *(("null", rng.permutation(sums)) for _ in range(SHUFFLES))):
                idx = arr % len(solved) if kind == "mod" else arr[arr < len(solved)]
                if len(idx) < 3:
                    continue
                sc = model.score([r for i in idx for r in solved[i]])
                d = best if target == "real" else null
                d[kind] = max(d[kind], sc)
    print(f"V6 GP sums as a book code into the {len(solved)} solved words: real {best}; word-order shuffles {null}")


def v7(st: dict[str, np.ndarray]) -> None:
    """Test fake word dividers by the word-length distribution against the solved text."""
    starts = np.nonzero(st["word"])[0]
    lens = np.diff(np.r_[starts, len(st["runes"])])
    solved = np.array([len(w) for ws in lp.plain_segments() for w in ws])
    cap = 12
    obs = np.bincount(np.minimum(lens, cap), minlength=cap + 1)[1:]
    ref = np.bincount(np.minimum(solved, cap), minlength=cap + 1)[1:] + 0.5
    exp = ref / ref.sum() * obs.sum()
    stat = ((obs - exp) ** 2 / exp).sum()
    q = 1 / lens.mean()
    geo = np.array([(1 - q) ** (k - 1) * q for k in range(1, cap)] + [(1 - q) ** (cap - 1)]) * obs.sum()
    gstat = ((obs - geo) ** 2 / geo).sum()
    print(
        f"V7 word lengths ({len(lens)} words, mean {lens.mean():.2f}; solved mean {solved.mean():.2f}): "
        f"against the solved plaintext chi-square {stat:.1f} (p {chi2.sf(stat, cap - 1):.3f}); "
        f"against geometric {gstat:.1f} (p {chi2.sf(gstat, cap - 1):.2g})"
    )


def width_class() -> np.ndarray:
    """Return each rune glyph width class, in thirds of the median box width."""
    d = np.load(lp.GLYPHS)
    w = d["box"][:, 3] - d["box"][:, 2]
    med = np.array([np.median(w[d["y"] == r]) for r in range(N)])
    return np.digitize(med, np.quantile(med, [1 / 3, 2 / 3]))


def v8(st: dict[str, np.ndarray], rng: np.random.Generator) -> None:
    """Test acrostics: whether marker-opening runes differ by glyph width class from random starts."""
    c, cls = st["runes"], width_class()
    starts = np.nonzero(st["word"])[0]
    pool = {k: starts[cls[c[starts]] == k] for k in range(3)}
    model = d2.MODEL
    for name in ("sent", "line", "page_start"):
        pos = np.nonzero(st[name])[0]
        obs = model.score(c[pos])
        null = np.array(
            [model.score(c[[rng.choice(pool[cls[c[i]]]) for i in pos]]) for _ in range(SHUFFLES)], dtype=float
        )
        print(
            f"V8 acrostic of {name} ({len(pos)} runes): {obs:.3f} against width-matched {null.mean():.3f}, "
            f"max {null.max():.3f}; hit {obs >= k1.HIT and obs > null.max()} :: {lp.latin(c[pos][:30])}"
        )


def encodings(text: str) -> dict[str, bytes]:
    """Return the byte encodings of page text that its hash is tried against."""
    r = [lp.IDX[ch] for ch in text if ch in lp.IDX]
    words = [w for w in re.split(r"[-.&§/%,;:\"\s]+", text) if any(ch in lp.IDX for ch in w)]
    latin_words = ["".join(lp.LATIN[lp.IDX[ch]] for ch in w if ch in lp.IDX) for w in words]
    stripped = re.sub(r"\s+", "", text)
    out = {
        "runes with marks": stripped.encode(),
        "runes only": "".join(ch for ch in text if ch in lp.IDX).encode(),
        "runes spaced": " ".join("".join(ch for ch in w if ch in lp.IDX) for w in words).encode(),
        "latin": "".join(latin_words).encode(),
        "latin spaced": " ".join(latin_words).encode(),
        "indices": bytes(r),
        "values": " ".join(str(int(t21.VALUES[x])) for x in r).encode(),
        "values joined": "".join(str(int(t21.VALUES[x])) for x in r).encode(),
    }
    out |= {f"{k} lower": v.lower() for k, v in out.items() if k.startswith("latin")}
    return out


def v9() -> None:
    """Hash every page, segment and the whole book, and compare with the page-56 hash."""
    pg = t3.pages()
    units = {f"page {n}": p for n, (_, p) in enumerate(pg)}
    units |= {f"segment {s}": "".join(p for x, p in pg if x == s) for s in sorted({x for x, _ in pg})}
    units["whole book"] = "".join(p for _, p in pg)
    algos = ("sha512", "sha3_512", "blake2b")
    tried, hits = 0, []
    for name, text in units.items():
        for enc, b in encodings(text).items():
            for variant in (b, b + b"\n"):
                for a in algos:
                    tried += 1
                    if hashlib.new(a, variant).hexdigest() == DWH:
                        hits.append(f"{name} {enc} {a}")
    print(
        f"V9 page-56 hash as a hash of the book: {tried} digests over {len(units)} units; whirlpool unavailable; hits {hits}"
    )


def walks(m: np.ndarray) -> tuple[int, bool, list[list[int]]]:
    """Return the longest walk, whether any covers the square, and every walk of 20+ cells, over all rules."""
    dirs4 = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    dirs8 = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    nums = {"index": m, "value": t21.VALUES[m], "phi": t21.PHI[m]}
    longest, full, long_walks = 0, False, []
    for v in nums.values():
        for dirs in (dirs4, dirs8):
            for rot in range(len(dirs)):
                step = v % len(dirs)
                for i0 in range(11):
                    for j0 in range(11):
                        i, j, seen, path = i0, j0, set(), []
                        while 0 <= i < 11 and 0 <= j < 11 and (i, j) not in seen:
                            seen.add((i, j))
                            path.append(int(m[i, j]))
                            di, dj = dirs[(int(step[i, j]) + rot) % len(dirs)]
                            i, j = i + di, j + dj
                        longest = max(longest, len(path))
                        full |= len(path) == 121
                        if len(path) >= 20:
                            long_walks.append(path)
    return longest, full, long_walks


def v10(rng: np.random.Generator) -> None:
    """Read the 2016 sentence as walking directions on the page 48 square and score the walks."""
    m = t21.square()
    model = d2.MODEL
    longest, full, ws = walks(m)
    real = max((model.score(w) for w in ws), default=-99.0)
    nl, nf, ns = [], 0, []
    for _ in range(SHUFFLES):
        a, b, w = walks(rng.permutation(m.ravel()).reshape(11, 11))
        nl.append(a)
        nf += b
        ns.append(max((model.score(x) for x in w), default=-99.0))
    print(
        f"V10 page 48 as walking directions: longest walk {longest} (shuffled squares mean {np.mean(nl):.1f}, max {max(nl)}); "
        f"covers all 121 {full} (shuffles {nf}/{len(nl)}); best walk score {real:.3f} against shuffle max {max(ns):.3f}; "
        f"hit {real >= k1.HIT and real > max(ns)}"
    )


def main() -> None:
    """Run tests V9, V7, V1 to V6, V8 and V10 and print their results."""
    rng = np.random.default_rng(3301)
    print(f"python {sys.version.split()[0]}; shuffles {SHUFFLES}; segment 10 (9 runes) left out")
    st = stream()
    v9()
    v7(st)
    v3(st)
    v2(st, rng)
    v5(st, rng=rng)
    v4(rng)
    v6(rng)
    v8(st, rng)
    v10(rng)
    v1(st, rng)


if __name__ == "__main__":
    main()
