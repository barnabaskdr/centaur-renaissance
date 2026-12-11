"""Roadmap #022.1 and #022.2: VIC-family hand ciphers on runes (a Nihilist square, a straddling checkerboard with chain
addition, a chain-addition keystream) through #006.1's fingerprint filter, and the lag-2 a·X·a count the skip rule
gives at each skip rate against the pages' 441.
Usage: lab.py run cicada-liber-primus liber_primus.bounds.other_ciphers.hand_ciphers
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.other_ciphers import historical_machines as z1
from liber_primus.bounds.other_ciphers import primitive_compositions as e1
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

N = lp.N
ROWS, COLS = 6, 5  # a 6 x 5 Polybius square; its 30th cell is empty
SINGLES = 7  # 8 runes on one digit leave the board one cell short of 29, so 7 singles and three prefix rows
KEYWORDS = ("DIVINITY", "FIRFUMFERENFE")
RATES = (0.0, 0.5, 0.81, 1.0)
OBSERVED_AXA = 441


def chain(seed: list[int], n: int) -> np.ndarray:
    """Return n chain-addition digits: each digit is the sum mod 10 of the digits ten and nine places back."""
    d = list(seed[:10])
    while len(d) < n:
        d.append((d[-10] + d[-9]) % 10)
    return np.array(d[:n])


def seed_digits(word: str) -> list[int]:
    """Return the first ten key digits from the rune indices of a keyword."""
    return [int(x) for r in e1.runes(word) for x in f"{r:02d}"][:10]


def nihilist(p: np.ndarray, *, key: list[int]) -> np.ndarray:
    """Encipher runes on a Nihilist square by adding the key coordinates."""
    k = np.resize(np.array(key), len(p))
    out = p.copy()
    for i, (x, y) in enumerate(zip(p, k, strict=True)):
        r, c = x // COLS, x % COLS
        while True:  # a sum on the empty cell adds the key once more
            r, c = (r + y // COLS) % ROWS, (c + y % COLS) % COLS
            if r * COLS + c < N:
                break
        out[i] = r * COLS + c
    return out


def board(order: list[int]) -> tuple[dict[int, str], dict[str, int]]:
    """Return the straddling checkerboard encode and decode tables for a rune order."""
    enc = {r: str(i) for i, r in enumerate(order[:SINGLES])}
    rest = order[SINGLES:]
    for j, r in enumerate(rest):
        enc[r] = f"{SINGLES + j // 10}{j % 10}"
    return enc, {v: k for k, v in enc.items()}


def straddle(p: np.ndarray, key: np.ndarray, enc: dict[int, str], dec: dict[str, int]) -> np.ndarray:
    """Encipher runes through the checkerboard with digit-wise key addition and decode the digits back."""
    digits = np.array([int(x) for r in p for x in enc[int(r)]])
    s = "".join(str(x) for x in (digits + key[: len(digits)]) % 10)
    out, i = [], 0
    while i < len(s):
        tok = s[i] if int(s[i]) < SINGLES else s[i : i + 2]
        if (len(tok) == 2 or int(tok) < SINGLES) and tok in dec:
            out.append(dec[tok])
        i += len(tok)
    return np.array(out)


def _sim(job: tuple[str, int, int]) -> tuple[str, int, list[np.ndarray]]:
    name, seg, _ = job
    plain, _ = z1.SIM_INPUT
    out = []
    for t, p in enumerate(plain[seg]):
        word = KEYWORDS[t % 2]
        if name == "AA1a Nihilist 6 x 5":
            out.append(nihilist(p=p, key=e1.runes(word)))
        elif name == "AA1b straddling checkerboard":
            freq = np.argsort(-np.bincount(np.concatenate([x[t] for x in plain]), minlength=N))
            enc, dec = board([int(x) for x in freq])
            out.append(straddle(p=p, key=chain(seed=seed_digits(word), n=2 * len(p) + 10), enc=enc, dec=dec))
        else:
            d = chain(seed=seed_digits(word), n=2 * len(p))
            out.append((p + (d[0::2] * 10 + d[1::2]) % N) % N)
    return name, seg, out


def axa(s: np.ndarray) -> int:
    """Count lag-2 a·X·a patterns where the middle rune differs."""
    return int(((s[:-2] == s[2:]) & (s[1:-1] != s[:-2])).sum())


def _skip(job: tuple[float, int]) -> tuple[float, int, int]:
    rate, t = job
    plain, _ = z1.SIM_INPUT
    rng = np.random.default_rng(t)
    total = dbl = 0
    for seg in plain:
        p = list(seg[t])
        c = np.array(k1.encipher(plain=p, k=rng.integers(0, N, 2 * len(p) + 2), off=0, rate=rate))
        total += axa(c)
        dbl += int((c[1:] == c[:-1]).sum())
    return rate, total, dbl


def aa2(pool: ProcessPoolExecutor) -> None:
    """Print the a·X·a count under the skip rule at each skip rate against the observed count."""
    rows = {r: [] for r in RATES}
    for rate, n, d in pool.map(_skip, [(r, t) for r in RATES for t in range(e1.TEXTS)], chunksize=10):
        rows[rate].append((n, d))
    print(f"AA2 a·X·a count under the skip rule ({e1.TEXTS} texts per rate; pages {OBSERVED_AXA})")
    means = []
    for r, v in rows.items():
        a = np.array(v)
        means.append((a[:, 0].mean(), a[:, 0].std()))
        print(f"   rate {r:.2f}: a·X·a {a[:, 0].mean():.1f} (sd {a[:, 0].std():.1f}); doublets {a[:, 1].mean():.1f}")
    mu = np.array([m for m, _ in means])
    sd = np.array([s for _, s in means])
    slope = (mu[-1] - mu[0]) / (RATES[-1] - RATES[0])
    if abs(slope) > 2 * sd.mean():
        order = np.argsort(mu)
        est = np.interp(OBSERVED_AXA, mu[order], np.array(RATES)[order])
        half = 1.96 * sd.mean() / abs(slope)
        print(f"   the count moves with the rate: estimate {est:.2f} (95% about ±{half:.2f})")
    else:
        print(
            f"   the count moves {slope:+.1f} from rate 0 to 1, within 2 sd ({2 * sd.mean():.1f}): no second estimate"
        )


def main() -> None:
    """Run the Nihilist, checkerboard and chain-addition fingerprints, then the a·X·a count."""
    rng = np.random.default_rng(3301)
    c, _st, obs = z1.observed()
    lengths = [len(s) for s in c]
    print(f"python {sys.version.split()[0]}; unsolved runes {sum(lengths)}; texts {e1.TEXTS}; keywords {KEYWORDS}")
    plain, sts = z1.windows(lengths=lengths, rng=rng)
    names = ("AA1a Nihilist 6 x 5", "AA1b straddling checkerboard", "AA1c chain-addition key")
    out: dict[str, list] = {n: [None] * len(lengths) for n in names}
    with ProcessPoolExecutor(max_workers=12, initializer=z1._init, initargs=(plain, sts)) as pool:
        for name, seg, cs in pool.map(_sim, [(n, s, 0) for n in names for s in range(len(lengths))]):
            n = min(len(x) for x in cs)
            out[name][seg] = np.stack([x[:n] for x in cs])
        print("AA1 fingerprint filter (observed value inside each statistic's 2.5-97.5% range)")
        for name, cs in out.items():
            starts = [
                np.resize(s[0], x.shape[1]) for s, x in zip(sts, cs, strict=True)
            ]  # a length-changing cipher keeps no word starts
            fp = e1.fingerprint(c=cs, starts=starts)
            bad = [
                k for k in fp if k != "pairs" and not np.percentile(fp[k], 2.5) <= obs[k] <= np.percentile(fp[k], 97.5)
            ]
            print(
                f"   {name}: doublet share {fp['doublet share'].mean():.4f} (observed {obs['doublet share']:.4f}); "
                f"{'SURVIVOR' if not bad else 'fails ' + ', '.join(bad)}",
                flush=True,
            )
        aa2(pool)


if __name__ == "__main__":
    main()
