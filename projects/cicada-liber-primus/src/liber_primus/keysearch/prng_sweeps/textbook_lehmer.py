"""Round #582: textbook and Lehmer generators. Lehmer x <- a x mod M (a 3301, 1033, 761; M 2^31-1, 2^61-1, 2^89-1),
Numerical Recipes ran0-ran3, Knuth's ran_array and Python 2's WichmannHill at #006.2's in-book seeds through
#004.2's skip beam; ran1 and ran2 over every idum below 2^31 through #212's sweep.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_sweeps.textbook_lehmer
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prng_era_generators import era_prngs_book_seeds as e2
from liber_primus.keysearch.prng_sweeps import seed_sweep_cost as r211
from liber_primus.keysearch.prng_sweeps import seed_sweep_drand_glibc as r212
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N, M31 = lp.N, (1 << 31) - 1
PARTS, NKEY, NTAB = 16, 4 * (d2.HEAD + d2.OFFSETS) + 64, 32
LEHMER = [(a, m) for m in (M31, (1 << 61) - 1, (1 << 89) - 1) for a in (3301, 1033, 761)]
KNUTH_TEST = 995235265  # rng.c's own check: ran_x[0] after ran_start(310952) and 2009 calls of ran_array(a, 1009)
R1 = (16807, M31, 127773, 2836)
R2A, R2B = (40014, 2147483563, 53668, 12211), (40692, 2147483399, 52774, 3791)


def _cdiv(a: int, *, b: int) -> int:
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def _schrage(x: int, *, p: tuple[int, int, int, int]) -> int:
    a, m, q, r = p
    k = _cdiv(x, b=q)
    x = a * (x - k * q) - r * k
    return x + m if x < 0 else x


def _f29(iy: int, *, im: int) -> int:
    t = np.float32(iy * (1.0 / im))
    t = np.float32(1.0 - 1.2e-7) if float(t) > 1.0 - 1.2e-7 else t
    return int(np.float32(29) * t)


def ran0(seed: int, n: int) -> list[int]:
    """Return n values of Numerical Recipes ran0 for a seed, scaled to 29."""
    idum, out = seed, []
    for _ in range(n):
        idum ^= 123459876
        idum = _schrage(idum, p=R1)
        out.append(_f29(idum, im=M31))
        idum ^= 123459876
    return out


def ran1(seed: int, n: int) -> list[int]:
    """ran1(&idum) after idum = -seed, as recipes_c-ansi/ran1.c."""
    idum = 1 if seed < 1 else seed
    iv = [0] * NTAB
    for j in range(NTAB + 7, -1, -1):
        idum = _schrage(idum, p=R1)
        if j < NTAB:
            iv[j] = idum
    iy, out = iv[0], []
    for _ in range(n):
        idum = _schrage(idum, p=R1)
        j = iy // (1 + (M31 - 1) // NTAB)
        iy, iv[j] = iv[j], idum
        out.append(_f29(iy, im=M31))
    return out


def ran2(seed: int, n: int) -> list[int]:
    """ran2(&idum) after idum = -seed, as recipes_c-ansi/ran2.c."""
    idum = 1 if seed < 1 else seed
    idum2, iv = idum, [0] * NTAB
    for j in range(NTAB + 7, -1, -1):
        idum = _schrage(idum, p=R2A)
        if j < NTAB:
            iv[j] = idum
    iy, out, imm1 = iv[0], [], R2A[1] - 1
    for _ in range(n):
        idum, idum2 = _schrage(idum, p=R2A), _schrage(idum2, p=R2B)
        j = iy // (1 + imm1 // NTAB)
        iy, iv[j] = iv[j] - idum2, idum
        iy = iy + imm1 if iy < 1 else iy
        out.append(_f29(iy, im=R2A[1]))
    return out


def ran3(seed: int, n: int) -> list[int]:
    """ran3(&idum) after idum = -seed, as recipes_c-ansi/ran3.c (Knuth's subtractive generator, MBIG 10^9)."""
    big = 1000000000
    mj = abs(161803398 - abs(seed)) % big
    ma = [0] * 56
    ma[55], mk = mj, 1
    for i in range(1, 55):
        ii = (21 * i) % 55
        ma[ii] = mk
        mk = mj - mk
        mk = mk + big if mk < 0 else mk
        mj = ma[ii]
    for _ in range(4):
        for i in range(1, 56):
            ma[i] -= ma[1 + (i + 30) % 55]
            ma[i] = ma[i] + big if ma[i] < 0 else ma[i]
    inext, inextp, out = 0, 31, []
    for _ in range(n):
        inext, inextp = inext % 55 + 1, inextp % 55 + 1
        mj = ma[inext] - ma[inextp]
        mj = mj + big if mj < 0 else mj
        ma[inext] = mj
        out.append(int(np.float32(29) * np.float32(mj * (1.0 / big))))
    return out


class Knuth:
    """rng.c (TAOCP 3.6, 2002 version): ran_start, ran_array and ran_arr_next's 100-of-1009 stream."""

    KK, LL, MM = 100, 37, 1 << 30

    def __init__(self, seed: int) -> None:
        kk, ll, mm = self.KK, self.LL, self.MM
        x = [0] * (kk + kk - 1)
        ss = (seed + 2) & (mm - 2)
        for j in range(kk):
            x[j] = ss
            ss <<= 1
            ss = ss - (mm - 2) if ss >= mm else ss
        x[1] += 1
        ss, t = seed & (mm - 1), 70 - 1
        while t:
            for j in range(kk - 1, 0, -1):
                x[j + j], x[j + j - 1] = x[j], 0
            for j in range(kk + kk - 2, kk - 1, -1):
                x[j - (kk - ll)] = (x[j - (kk - ll)] - x[j]) & (mm - 1)
                x[j - kk] = (x[j - kk] - x[j]) & (mm - 1)
            if ss & 1:
                for j in range(kk, 0, -1):
                    x[j] = x[j - 1]
                x[0] = x[kk]
                x[ll] = (x[ll] - x[kk]) & (mm - 1)
            if ss:
                ss >>= 1
            else:
                t -= 1
        self.x = [0] * kk
        for j in range(ll):
            self.x[j + kk - ll] = x[j]
        for j in range(ll, kk):
            self.x[j - ll] = x[j]
        for _ in range(10):
            self.array(kk + kk - 1)

    def array(self, n: int) -> list[int]:
        """Fill and return n values of Knuth's ran_array lagged-Fibonacci recurrence, updating the state."""
        kk, ll, mm, rx = self.KK, self.LL, self.MM, self.x
        aa = rx[:] + [0] * (n - kk)
        for j in range(kk, n):
            aa[j] = (aa[j - kk] - aa[j - ll]) & (mm - 1)
        j = n
        for i in range(ll):
            rx[i] = (aa[j - kk] - aa[j - ll]) & (mm - 1)
            j += 1
        for i in range(ll, kk):
            rx[i] = (aa[j - kk] - rx[i - ll]) & (mm - 1)
            j += 1
        return aa

    def stream(self, n: int) -> list[int]:
        """Return n values of Knuth's ran_array output, taking KK per block of 1009."""
        out: list[int] = []
        while len(out) < n:
            out += self.array(1009)[: self.KK]
        return out[:n]


def wichmann(seed: int, *, n: int) -> list[int]:
    """Python 2.7 random.WichmannHill(seed); randrange(29) and choice are int(random() * 29) there."""
    a, x = divmod(seed, 30268)
    a, y = divmod(a, 30306)
    a, z = divmod(a, 30322)
    x, y, z, out = x + 1, y + 1, z + 1, []
    for _ in range(n):
        x, y, z = 171 * x % 30269, 172 * y % 30307, 170 * z % 30323
        out.append(int((x / 30269.0 + y / 30307.0 + z / 30323.0) % 1.0 * 29))
    return out


def lehmer(seed: int, *, a: int, m: int, n: int) -> list[int]:
    """Return n values of the Lehmer generator x <- a x mod m, scaled to 29."""
    x, out = seed % m, []
    for _ in range(n):
        x = a * x % m
        out.append(x * N // m)
    return out


def keys(seed: int) -> list[tuple[str, list[int]]]:
    """Every family's key at one seed; the C generators take seeds as a 31-bit long, larger ones reduced mod 2^31."""
    out = [(f"Lehmer {a} mod 2^{m.bit_length()}-1", lehmer(seed, a=a, m=m, n=NKEY)) for a, m in LEHMER if seed % m]
    s = seed % (1 << 31)
    out += [(f"NR {g.__name__}", g(s, NKEY)) for g in (ran0, ran1, ran2, ran3)]
    kn = Knuth(s)
    raw, nxt = kn.array(NKEY), Knuth(s).stream(NKEY)
    for form, v in (("ran_array", raw), ("ran_arr_next", nxt)):
        out += [(f"Knuth {form} mod 29", [x % N for x in v]), (f"Knuth {form} floor", [x * N >> 30 for x in v])]
    return [*out, ("Python 2 WichmannHill", wichmann(seed, n=NKEY))]


def _vschrage(x: np.ndarray, *, p: tuple[int, int, int, int]) -> np.ndarray:
    a, m, q, r = p
    k = x // q
    x = a * (x - k * q) - r * k
    return np.where(x < 0, x + m, x)


def _vf29(iy: np.ndarray, *, im: int) -> np.ndarray:
    t = (iy * (1.0 / im)).astype(np.float32)
    t = np.where(t > 1.0 - 1.2e-7, np.float32(1.0 - 1.2e-7), t)
    return (np.float32(29) * t).astype(np.int64)


def vran(seeds: np.ndarray, *, n: int, two: bool) -> np.ndarray:
    """ran1 (two False) or ran2 for a batch of seeds in [0, 2^31), as the scalar forms above."""
    p, im = (R2A, R2A[1]) if two else (R1, M31)
    idum = np.maximum(seeds.astype(np.int64), 1)
    idum2, iv, rows = idum.copy(), np.empty((len(seeds), NTAB), dtype=np.int64), np.arange(len(seeds))
    for j in range(NTAB + 7, -1, -1):
        idum = _vschrage(idum, p=p)
        if j < NTAB:
            iv[:, j] = idum
    iy, out = iv[:, 0].copy(), np.empty((len(seeds), n), dtype=np.int64)
    ndiv = 1 + (im - 1) // NTAB
    for t in range(n):
        idum = _vschrage(idum, p=p)
        j = iy // ndiv
        if two:
            idum2 = _vschrage(idum2, p=R2B)
            iy = iv[rows, j] - idum2
            iy = np.where(iy < 1, iy + im - 1, iy)
        else:
            iy = iv[rows, j]
        iv[rows, j] = idum
        out[:, t] = _vf29(iy, im=im)
    return out


def verify() -> dict[str, bool]:
    """Check Knuth's generator against his test value and the vectorised ran1 and ran2 per seed."""
    kn = Knuth(310952)
    for _ in range(2009):
        kn.array(1009)
    kn2 = Knuth(310952)
    for _ in range(1009):
        kn2.array(2009)
    seeds = np.arange(100, dtype=np.int64) * 21474799 + 3301
    v1 = all((vran(seeds, n=40, two=False)[i] == ran1(int(s), 40)).all() for i, s in enumerate(seeds))
    v2 = all((vran(seeds, n=40, two=True)[i] == ran2(int(s), 40)).all() for i, s in enumerate(seeds))
    return {"Knuth rng.c test": kn.x[0] == KNUTH_TEST == kn2.x[0], "NR ran1 batch": bool(v1), "NR ran2 batch": bool(v2)}


def seed_work(seed: int) -> list[tuple]:
    """Search every key form for a seed against each segment and its permuted copy."""
    out = []
    for name, k in keys(seed):
        for i, c, cn in d2.CIPHERS:
            sc, desc = d2.best_over(c, k=k, model=d2.MODEL)
            scn, _ = d2.best_over(cn, k=k, model=d2.MODEL)
            out.append((sc, scn, seed, name, i, desc))
    return out


r211.GENERATORS.clear()
r211.GENERATORS.update(
    {
        "NR ran1 int(29*ran)": lambda s, n: vran(s, n=n, two=False),
        "NR ran2 int(29*ran)": lambda s, n: vran(s, n=n, two=True),
    }
)
r211.verify = verify  # ty: ignore[invalid-assignment]  # deliberate override: this round's references
r212.SPAN = (1 << 31) // PARTS


def main() -> None:
    """Verify the references, then run the STAGE (control, seeds or sweep)."""
    stage = os.environ["STAGE"]
    print(f"references: {verify()}", flush=True)
    if stage == "control":
        held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
        for name, k in keys(3301):
            c = k1.encipher(plain=d2.plain[3][: d2.HEAD], k=np.array(k), off=5)
            sc, desc = d2.best_over(c, k=k, model=held)
            print(f"control {name} seed 3301 at offset 5: {sc:.3f} ({desc[:22]}); hit {sc >= d2.HIT}", flush=True)
        return
    rules_clean("582")
    if stage == "seeds":
        seeds = sorted({1, *e2.seeds()})
        with ProcessPoolExecutor(max_workers=12) as pool:
            rows = [r for rs in pool.map(seed_work, seeds) for r in rs]
        real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
        print(f"seeds {len(seeds)}; decodes {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}")
        for r in sorted(rows, key=lambda r: -r[0])[:5]:
            print(f"  {r[0]:.3f} seg {r[4]} seed {r[2]} {r[3]} {r[5]}", flush=True)
    elif stage == "sweep":
        r212.main()


if __name__ == "__main__":
    main()
