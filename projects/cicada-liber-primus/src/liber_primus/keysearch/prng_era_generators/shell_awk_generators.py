"""Round #550: shell and awk generators. Every effective seed of bash < 5.1's $RANDOM (31 bits) and mawk 1.3.3's Park-
Miller rand() through #212's sweep; gawk 4.0, gawk 4.1.4+ and BWK awk at their default and #006.2's in-book seeds
through #004.2's skip beam. Stages: control, awk, sweep (SWEEP_PART i/16).
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_era_generators.shell_awk_generators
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

N, M = lp.N, 0x7FFFFFFF
PARTS = 16
NKEY = 4 * (d2.HEAD + d2.OFFSETS) + 64


def bash(seeds: np.ndarray, n: int) -> np.ndarray:
    """$RANDOM % 29 after RANDOM=seed; outputs use state bits 16-30, so seeds mod 2^31 cover every key."""
    x = seeds.astype(np.uint64) & np.uint64(0xFFFFFFFF)
    out = np.empty((len(seeds), n), dtype=np.int64)
    for j in range(n):
        x = (x * np.uint64(1103515245) + np.uint64(12345)) & np.uint64(0xFFFFFFFF)
        out[:, j] = ((x >> np.uint64(16)) & np.uint64(32767)).astype(np.int64) % N
    return out


def mawk(states: np.ndarray, n: int) -> np.ndarray:
    """mawk 1.3.3 bi_rand: s = 16807 s mod (2^31 - 1), rand = s / M; srand(x) only picks the starting state."""
    s = states.astype(np.int64) % M
    out = np.empty((len(states), n), dtype=np.int64)
    for j in range(n):
        s = s * 16807 % M
        out[:, j] = s * N // M
    return out


def mawk_ref(seed: float, *, n: int) -> list[int]:
    """bi_srand then bi_rand as written in mawk 1.3.3's bi_funct.c, one seed at a time."""
    s = (int(seed) & M) % M + 1
    s = M - 1 if s == M else s
    s = 16807 * (s % 127773) - 2836 * (s // 127773)
    s = s + M if s <= 0 else s
    out = []
    for _ in range(n):
        s = 16807 * (s % 127773) - 2836 * (s // 127773)
        s = s + M if s <= 0 else s
        out.append(int(s / M * N))
    return out


def mawk_state(seed: int) -> int:
    """The state after srand(seed)'s single crank, which the sweep's index names."""
    s = (seed & M) % M + 1
    return 16807 * (M - 1 if s == M else s) % M


def verify() -> dict[str, bool]:
    """Check the bash and mawk ports against the reference generators on 100 seeds."""
    seeds = np.arange(100, dtype=np.int64) * 104729 + 3301
    b = all(
        (bash(seeds[i : i + 1], 20)[0] == [v % N for v in e2.bash_random(seed=int(s), n=20)]).all()
        for i, s in enumerate(seeds)
    )
    m = all((mawk(np.array([mawk_state(int(s))]), 20)[0] == mawk_ref(float(s), n=20)).all() for s in seeds.tolist())
    return {"bash $RANDOM % 29": bool(b), "mawk 1.3.3 int(rand()*29)": bool(m)}


def _good(x: int) -> int:
    x &= 0xFFFFFFFF
    x = x - (1 << 32) if x >= 1 << 31 else x
    x = 123459876 if x == 0 else x
    hi = int(x / 127773)
    x = 16807 * (x - hi * 127773) - 2836 * hi
    return (x + M if x < 0 else x) & 0xFFFFFFFF


class BSDRandom:
    """gawk's support/random.c (TYPE_4, optional 512-slot shuffle) or glibc's TYPE_3 random(), as BWK awk calls it."""

    def __init__(self, seed: int, *, deg: int, sep: int, shuffle: bool) -> None:
        st = [seed & 0xFFFFFFFF or (1 if deg == 31 else 0)]  # glibc seeds 0 as 1
        for _ in range(1, deg):
            st.append(_good(st[-1]))
        self.st, self.f, self.r, self.deg = st, sep, 0, deg
        self.shuffle, self.init, self.buf, self.s = shuffle, True, [0] * 512, 0
        for _ in range(10 * deg):
            self.random()

    def old(self) -> int:
        """Advance the additive-feedback state and return the next 31-bit value."""
        st = self.st
        st[self.f] = (st[self.f] + st[self.r]) & 0xFFFFFFFF
        v = (st[self.f] >> 1) & M
        self.f, self.r = (self.f + 1) % self.deg, (self.r + 1) % self.deg
        return v

    def random(self) -> int:
        """Return the next BSD random() value, with the gawk 4.1.4+ shuffle table when enabled."""
        if not self.shuffle:
            return self.old()
        if self.init:
            self.buf, self.s, self.init = [self.old() for _ in range(512)], 0, False
            self.s = self.old()
        r, k = self.old(), self.s & 511
        self.s, self.buf[k] = self.buf[k], r
        return self.s


def awk_keys(seed: int) -> list[tuple[str, list[int]]]:
    """Return the key lists gawk 4.0, gawk 4.1.4+ and BWK awk give a seed."""
    g40, g5, bwk = (
        BSDRandom(seed, deg=63, sep=1, shuffle=False),
        BSDRandom(seed, deg=63, sep=1, shuffle=True),
        BSDRandom(seed, deg=31, sep=3, shuffle=False),
    )
    k40 = [int((g40.random() % M) / M * N) for _ in range(NKEY)]
    k5 = []
    for _ in range(NKEY):
        d1, d2_ = g5.random(), g5.random()
        k5.append(int((0.5 + (d1 / 2**31 + d2_) / 2**31 - 0.5) * N))
    kb = [int(bwk.random() / 2**31 * N) for _ in range(NKEY)]
    return [("gawk 4.0 int(rand()*29)", k40), ("gawk 4.1.4+ int(rand()*29)", k5), ("BWK awk int(rand()*29)", kb)]


def awk_work(seed: int) -> list[tuple]:
    """Search every key form for a seed against each segment and its permuted copy."""
    out = []
    for name, k in awk_keys(seed):
        for i, c, cn in d2.CIPHERS:
            sc, desc = d2.best_over(c, k=k, model=d2.MODEL)
            scn, _ = d2.best_over(cn, k=k, model=d2.MODEL)
            out.append((sc, scn, seed, name, i, desc))
    return out


r211.GENERATORS.clear()
r211.GENERATORS.update({"bash $RANDOM % 29": bash, "mawk 1.3.3 int(rand()*29)": mawk})
r211.verify = verify  # ty: ignore[invalid-assignment]  # deliberate override: this round's references
r212.SPAN = (1 << 31) // PARTS


def main() -> None:
    """Verify the references, then run the STAGE (control, awk or sweep)."""
    stage = os.environ["STAGE"]
    print(f"references: {verify()}", flush=True)
    seeds = sorted({1, *e2.seeds()})
    if stage == "control":
        held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
        for name, k in awk_keys(3301):
            c = k1.encipher(plain=d2.plain[3][: d2.HEAD], k=np.array(k), off=5)
            sc, desc = d2.best_over(c, k=k, model=held)
            print(f"control {name} srand(3301) at offset 5: {sc:.3f} ({desc[:22]}); hit {sc >= d2.HIT}", flush=True)
        return
    rules_clean("550")
    if stage == "awk":
        with ProcessPoolExecutor(max_workers=12) as pool:
            rows = [r for rs in pool.map(awk_work, seeds) for r in rs]
        real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
        print(f"awk seeds {len(seeds)}; decodes {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}")
        for r in sorted(rows, key=lambda r: -r[0])[:5]:
            print(f"  {r[0]:.3f} seg {r[4]} seed {r[2]} {r[3]} {r[5]}", flush=True)
    elif stage == "sweep":
        r212.main()


if __name__ == "__main__":
    main()
