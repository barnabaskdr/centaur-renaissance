"""Round #602, sweep stage: C++11 minstd (a 16807 or 48271, M 2^31 - 1) at every state through % 29, libstdc++'s and
libc++'s uniform_int_distribution(0, 28), libstdc++'s uniform_real_distribution read as floor(29x), and 48271 as
floor(29 v / M) (16807's is mawk, swept by #550). #212's sweep in 32 parts of 2^26 states (SWEEP_PART i/32).
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_sweeps.minstd_state_sweep
"""

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prng_sweeps import seed_sweep_cost as r211
from liber_primus.keysearch.prng_sweeps import seed_sweep_drand_glibc as r212

N, M = lp.N, 0x7FFFFFFF
PARTS = 32
R = M - 1  # minstd's output range: 1 to M - 1
SCALE = (R - 1) // N  # libstdc++ downscaling: urngrange (R - 1) over 29 values
PAST = N * SCALE
Y0 = (R >> 5) << 5  # libc++ independent_bits_engine: 5 bits from one call, outputs of y0 and above redrawn
WORK = lp.WORK / "r602_cpp"


def raw(states: np.ndarray, a: int, n: int) -> np.ndarray:
    """Return the next n outputs of minstd with multiplier a from each state."""
    s = states.astype(np.int64) % M
    out = np.empty((len(states), n), dtype=np.int64)
    for j in range(n):
        s = s * a % M
        out[:, j] = s
    return out


def _first(vals: np.ndarray, *, ok: np.ndarray, n: int) -> np.ndarray:
    idx = np.argsort(~ok, axis=1, kind="stable")[:, :n]
    return np.take_along_axis(vals, idx, axis=1)


def mod29(a: int) -> Callable[[np.ndarray, int], np.ndarray]:
    """Return a minstd generator for multiplier a read as raw % 29."""
    return lambda states, n: raw(states, a, n) % N


def stdcxx_int(a: int) -> Callable[[np.ndarray, int], np.ndarray]:
    """Return a generator for multiplier a read through libstdc++'s uniform_int_distribution(0, 28)."""

    def f(states: np.ndarray, n: int) -> np.ndarray:
        u = raw(states, a, n + 4) - 1
        return _first(u // SCALE, ok=u < PAST, n=n)

    return f


def libcxx_int(a: int) -> Callable[[np.ndarray, int], np.ndarray]:
    """Return a generator for multiplier a read through libc++'s uniform_int_distribution(0, 28)."""

    def f(states: np.ndarray, n: int) -> np.ndarray:
        u = raw(states, a, n * 5 // 4 + 40) - 1
        low = u & 31
        return _first(low, ok=(u < Y0) & (low < N), n=n)

    return f


def stdcxx_real(a: int) -> Callable[[np.ndarray, int], np.ndarray]:
    """generate_canonical<double, 53>: two calls, sum = u1 + u2 * R in doubles, over R * R, kept below 1."""

    def f(states: np.ndarray, n: int) -> np.ndarray:
        u = (raw(states, a, 2 * n) - 1).astype(np.float64)
        x = (u[:, 0::2] + u[:, 1::2] * float(R)) / (float(R) * float(R))
        x = np.where(x >= 1.0, np.nextafter(1.0, 0.0), x)
        return np.floor(x * N).astype(np.int64)

    return f


def floor29(a: int) -> Callable[[np.ndarray, int], np.ndarray]:
    """Return a generator for multiplier a read as floor(29 v / M)."""
    return lambda states, n: raw(states, a, n) * N // M


GENERATORS: dict[str, Callable[[np.ndarray, int], np.ndarray]] = {
    f"minstd {a} {kind}": make(a)
    for a in (16807, 48271)
    for kind, make in (("% 29", mod29), ("libstdc++ int", stdcxx_int), ("libc++ int", libcxx_int),
                       ("libstdc++ real", stdcxx_real))
} | {"minstd 48271 floor(29 v / M)": floor29(48271)}  # fmt: skip

CPP = """#include <cstdio>
#include <random>
int main(int argc, char** argv) {
  unsigned long s; while (std::scanf("%lu", &s) == 1) {
    std::minstd_rand0 a0(s), b0(s), c0(s), d0(s); std::minstd_rand a1(s), b1(s), c1(s), d1(s), e1(s);
    std::uniform_int_distribution<int> d(0, 28); std::uniform_real_distribution<double> r(0.0, 1.0);
    for (int i = 0; i < 40; i++) std::printf("%d %d %d %d %d %d %d %d %d ", int(a0() % 29), d(b0), int(r(c0) * 29),
      int(a1() % 29), d(b1), int(r(c1) * 29), int(e1() * 29ULL / 2147483647ULL), d(d0), d(d1));
    std::printf("\\n"); } }
"""


def cxx(compiler: list[str], *, tag: str, seeds: list[int]) -> np.ndarray:
    """Return 40 rounds of the nine readouts per seed from a real C++ build (libstdc++ or libc++)."""
    WORK.mkdir(parents=True, exist_ok=True)
    src, exe = WORK / "ref.cpp", WORK / f"ref_{tag}"
    src.write_text(CPP)
    subprocess.run([*compiler, "-O2", "-ffp-contract=off", "-std=c++11", str(src), "-o", str(exe)], check=True)
    res = subprocess.run([str(exe)], input="\n".join(map(str, seeds)), capture_output=True, text=True, check=True)
    return np.array([list(map(int, ln.split())) for ln in res.stdout.splitlines()]).reshape(len(seeds), 40, 9)


def verify() -> dict[str, bool]:
    """Check each generator against a real build: libstdc++ (Homebrew GCC) and libc++ (Apple clang)."""
    seeds = [1, 2, 3301, 1033, 761, 123456789, 2147483646, *range(10_000, 10_100)]
    states = np.array([s % M or 1 for s in seeds])
    gxx = sorted(Path("/opt/homebrew/bin").glob("g++-[0-9]*"))
    gnu = cxx(
        compiler=[str(gxx[-1]), "-D_GLIBCXX_USE_OLD_GENERATE_CANONICAL"], tag="gnu", seeds=seeds
    )  # the 2012-14 form
    llvm = cxx(compiler=["/usr/bin/clang++", "-stdlib=libc++"], tag="llvm", seeds=seeds)
    g = GENERATORS
    return {
        "% 29": bool((g["minstd 16807 % 29"](states, 40) == gnu[:, :, 0]).all()
                     and (g["minstd 48271 % 29"](states, 40) == gnu[:, :, 3]).all()),
        "libstdc++ int": bool((g["minstd 16807 libstdc++ int"](states, 40) == gnu[:, :, 1]).all()
                              and (g["minstd 48271 libstdc++ int"](states, 40) == gnu[:, :, 4]).all()),
        "libstdc++ real": bool((g["minstd 16807 libstdc++ real"](states, 40) == gnu[:, :, 2]).all()
                               and (g["minstd 48271 libstdc++ real"](states, 40) == gnu[:, :, 5]).all()),
        "floor(29 v / M)": bool((g["minstd 48271 floor(29 v / M)"](states, 40) == gnu[:, :, 6]).all()),
        "libc++ int": bool((g["minstd 16807 libc++ int"](states, 40) == llvm[:, :, 7]).all()
                           and (g["minstd 48271 libc++ int"](states, 40) == llvm[:, :, 8]).all()),
    }  # fmt: skip


r211.GENERATORS.clear()
r211.GENERATORS.update(GENERATORS)
r211.verify = verify  # ty: ignore[invalid-assignment]  # deliberate override: this round's references
vars(r212)["SPAN"] = (1 << 31) // PARTS


def main() -> None:
    """Run the reference check when STAGE is verify, otherwise hand over to #212's sweep."""
    if os.environ.get("STAGE") == "verify":
        print(f"python {sys.version.split()[0]}; references {verify()}")
        return
    r212.main()


if __name__ == "__main__":
    main()
