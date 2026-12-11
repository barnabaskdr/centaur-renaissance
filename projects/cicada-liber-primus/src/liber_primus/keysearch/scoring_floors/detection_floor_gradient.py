"""Roadmap #024.1, #024.2 and #024.4: the detection floor f*(T) of a search of T decryptions, from Gumbel-extrapolated
null maxima and planted keys with scattered or block errors; whether a discriminant of trigram, prime and word
statistics lowers it; and a skip decoder keeping both branches, ranked by the prefix's IoC.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.scoring_floors.detection_floor_gradient
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.affine_power_maps import substitution_blind_test as ab1
from liber_primus.keysearch.cribs_and_gates import prime_sentence_gate as w2
from liber_primus.keysearch.scoring_floors import planted_segment_floors as y1
from liber_primus.keysearch.scoring_floors import search_closeness_calibration as x1
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt

N = lp.N
FRACTIONS = np.round(np.arange(0, 1.001, 0.05), 2)
WRONG = 100_000
TRIALS = 40
BLOCK = 20
SIZES = [10**e for e in range(2, 10)]
MEASURED = (10**2, 10**3, 10**4)
WHOLE_WRONG = 2000
WIDTHS = (1, 16, 256)
PRUNE_FROM = 50
NULL_OFFSETS = 2000
K2_SIZE = 196 * 65536
SENTENCES = w2.sentence_lengths(4)


def blocks(k: np.ndarray, f: float, lo: int, hi: int, rng: np.random.Generator) -> list[int]:
    """Return the key with whole blocks corrupted, each kept with probability f."""
    out = k.copy()
    starts = np.arange(lo, hi, BLOCK)
    for s in starts[rng.random(len(starts)) >= f]:
        out[s : s + BLOCK] = (out[s : s + BLOCK] + rng.integers(1, N, len(out[s : s + BLOCK]))) % N
    return list(out)


def gumbel(maxima: np.ndarray, *, size: int) -> tuple[float, float]:
    """Return the Gumbel location and scale of maxima over blocks of the given size, by moments, rebased to size 1."""
    scale = float(maxima.std() * np.sqrt(6) / np.pi)
    return float(maxima.mean() - 0.5772 * scale - scale * np.log(size)), scale


def expected_max(null: np.ndarray, *, sizes: list[int], block: int = 100) -> dict[int, tuple[float, str]]:
    """Return each size's expected null maximum: measured over blocks where 10 fit, else Gumbel-extrapolated."""
    loc, scale = gumbel(maxima=null[: len(null) // block * block].reshape(-1, block).max(axis=1), size=block)
    out = {}
    for t in sizes:
        fit = loc + scale * (np.log(t) + 0.5772)
        if len(null) // t >= 10:
            out[t] = (float(null[: len(null) // t * t].reshape(-1, t).max(axis=1).mean()), f"measured, fit {fit:.3f}")
        else:
            out[t] = (float(fit), "Gumbel")
    return out


def floor(planted: dict[float, np.ndarray], level: float) -> float | None:
    """Return the smallest fraction whose median planted score exceeds the level, or None."""
    return next((f for f, v in planted.items() if np.median(v) > level), None)


def _head(job: tuple[str, float, int]) -> float:
    pattern, f, seed = job
    _plain, c, m, k, _ = y1.setting()
    c = c[: k1.HEAD]
    rng = np.random.default_rng(seed)
    bad = x1.corrupt if pattern == "scattered" else blocks
    kk = bad(k=k, f=f, lo=x1.OFF, hi=x1.OFF + 2 * len(c) + 8, rng=rng)
    return decrypt(c, k=kk, off=x1.OFF, sign=1, model=m)[0]


def ac1(pool: ProcessPoolExecutor) -> None:
    """Print the null trigram maximum and the planted medians for scattered and block errors."""
    null = np.array(list(pool.map(_head, [("scattered", 0.0, 10**7 + t) for t in range(WRONG)], chunksize=500)))
    ex = expected_max(null=null, sizes=SIZES)
    print(
        f"AC1 trigram score of the {k1.HEAD}-rune head: {WRONG} wrong decryptions, mean {null.mean():.3f}, sd {null.std():.3f}"
    )
    print(
        "   expected null maximum: "
        + "; ".join(f"T 1e{int(np.log10(t))} {v:.3f} ({how})" for t, (v, how) in ex.items())
    )
    for pattern in ("scattered", "blocks"):
        jobs = [(pattern, float(f), 1000 * i + t) for i, f in enumerate(FRACTIONS) for t in range(TRIALS)]
        res = np.array(list(pool.map(_head, jobs, chunksize=20))).reshape(len(FRACTIONS), TRIALS)
        planted = {float(f): r for f, r in zip(FRACTIONS, res, strict=True)}
        print(f"   {pattern}: median " + " ".join(f"{f:.2f}:{np.median(v):.3f}" for f, v in planted.items()))
        print(
            f"   {pattern} f*(T): " + "; ".join(f"1e{int(np.log10(t))} {floor(planted, v)}" for t, (v, _) in ex.items())
        )


def _whole(job: tuple[float, int]) -> tuple[float, float, float]:
    f, seed = job
    _plain, c, m, k, lengths = y1.setting()
    kk = x1.corrupt(k=k, f=f, lo=x1.OFF, hi=x1.OFF + 2 * len(c) + 8, rng=np.random.default_rng(seed))
    sc, p = decrypt(c, k=kk, off=x1.OFF, sign=1, model=m)
    kp, n, _ = w2.gate(plain=list(p), lengths=SENTENCES)
    return sc, kp / n, y1.word_share(p=list(p), lengths=lengths)


def ac2(pool: ProcessPoolExecutor) -> None:
    """Fit a trigram, prime and word discriminant on segment 4 and compare its floor with trigram's."""
    wrong = np.array(list(pool.map(_whole, [(0.0, 2 * 10**7 + t) for t in range(WHOLE_WRONG)], chunksize=20)))
    jobs = [(float(f), 3 * 10**7 + 1000 * i + t) for i, f in enumerate(FRACTIONS) for t in range(TRIALS)]
    res = np.array(list(pool.map(_whole, jobs, chunksize=10))).reshape(len(FRACTIONS), TRIALS, 3)
    half, th = WHOLE_WRONG // 2, TRIALS // 2
    target = res[list(FRACTIONS).index(0.5), :th]
    mu0, mu1 = wrong[:half].mean(axis=0), target.mean(axis=0)
    cov = np.cov(np.vstack([wrong[:half] - mu0, target - mu1]).T)
    w = np.linalg.solve(cov, mu1 - mu0)
    print(
        f"AC2 segment 4 whole ({len(y1.setting()[1])} runes): weights trigram, prime share, word share {np.round(w, 3)}"
    )
    for name, proj in (("trigram", lambda x: x[..., 0]), ("combined", lambda x: x @ w)):
        level = float(proj(wrong[half:]).max())
        planted = {float(f): proj(r[th:]) for f, r in zip(FRACTIONS, res, strict=True)}
        print(f"   {name}: held-out f*(1e3) {floor(planted, level)} (max of {WHOLE_WRONG - half} wrong {level:.3f})")
    print(
        "   mean prime share " + " ".join(f"{f:.2f}:{r[:, 1].mean():.3f}" for f, r in zip(FRACTIONS, res, strict=True))
    )


def branch(c: np.ndarray, k: np.ndarray, off: int, width: int) -> float:
    """Decode under the skip rule keeping both branches wherever a skip is possible; return the best path's IoC."""
    j = np.array([off])
    counts = np.zeros((1, N), int)
    s = np.zeros(1, int)
    for i in range(len(c)):
        if i:
            cond = c[i] == (c[i - 1] - k[j] + k[j + 1]) % N
            j = np.r_[j, j[cond] + 1]
            counts, s = np.vstack([counts, counts[cond]]), np.r_[s, s[cond]]
        r = (c[i] - k[j]) % N
        s = s + 2 * counts[np.arange(len(j)), r]
        counts[np.arange(len(j)), r] += 1
        j = j + 1
        if i + 1 >= PRUNE_FROM and len(j) > width:
            keep = np.argsort(-s, kind="stable")[:width]
            j, counts, s = j[keep], counts[keep], s[keep]
    n = len(c)
    return float(s.max() / (n * (n - 1)) * N)


def _branch(job: tuple[int, int, int]) -> float:
    t, off, width = job
    return branch(c=CTRL[t], k=KEY, off=off, width=width)


KEY = np.array(k1.text_streams()["Blake, Book of Urizen :: phi(prime)"])
_cr = np.random.default_rng(7)
_plain = [r for w in lp.plain_segments()[3] for r in w][: ab1.HEAD]
CTRL = [
    np.array(k1.encipher(plain=[int(sg[r]) for r in _plain], k=KEY, off=ab1.OFF))
    for sg in (_cr.permutation(N) for _ in range(ab1.CONTROLS))
]


def ac4(pool: ProcessPoolExecutor) -> None:
    """Test the branching skip decoder's IoC power against wrong-offset nulls at each width."""
    rng = np.random.default_rng(3301)
    offs = rng.integers(0, len(KEY) - 3 * ab1.HEAD, NULL_OFFSETS)
    offs = np.where(np.abs(offs - ab1.OFF) < 2 * ab1.HEAD, offs + 4 * ab1.HEAD, offs)
    print(
        f"AC4 branching decoder on {ab1.CONTROLS} planted texts of {ab1.HEAD} runes; null {NULL_OFFSETS} wrong offsets"
    )
    for width in WIDTHS:
        ctrl = np.array(list(pool.map(_branch, [(t, ab1.OFF, width) for t in range(ab1.CONTROLS)])))
        jobs = [(t % ab1.CONTROLS, int(o), width) for t, o in enumerate(offs)]
        null = np.array(list(pool.map(_branch, jobs, chunksize=20)))
        level, how = expected_max(null=null, sizes=[K2_SIZE])[K2_SIZE]
        lo = float(np.percentile(ctrl, 5))
        print(
            f"   width {width}: controls IoC {ctrl.min():.3f}-{ctrl.max():.3f} (5th percentile {lo:.3f}); null mean "
            f"{null.mean():.3f}, max {null.max():.3f}; expected max at T {K2_SIZE} {level:.3f} ({how}); power {lo > level}"
        )


def main() -> None:
    """Run the three analyses over a shared process pool."""
    print(f"python {sys.version.split()[0]}; fractions {FRACTIONS[0]}-{FRACTIONS[-1]} by 0.05; {TRIALS} trials per f")
    with ProcessPoolExecutor(max_workers=4) as pool:
        ac4(pool)
        ac2(pool)
        ac1(pool)


if __name__ == "__main__":
    main()
