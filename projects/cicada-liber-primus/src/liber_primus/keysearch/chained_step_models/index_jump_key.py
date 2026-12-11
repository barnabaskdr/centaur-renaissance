"""Round #232: k_i = s(j_i) over the primes (phi(p) or p mod 29), the index advancing by 1 + g(x) after each rune, x
the plaintext or ciphertext rune and g its index, prime value or phi(prime value); every start to 65,535 by a
30-rune prefilter, then a skip-aware beam on 200-rune heads beside permuted copies, one planted control per form.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.chained_step_models.index_jump_key
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import BEAM

STARTS, PRE, TOP, RATE = 65_536, 30, 8, 0.81
SIEVE = np.ones(2_000_000, dtype=bool)
SIEVE[:2] = False
for _q in range(2, 1415):
    if SIEVE[_q]:
        SIEVE[_q * _q :: _q] = False
PRIMES = np.flatnonzero(SIEVE)
STREAMS = {"phi(prime)": (PRIMES - 1) % lp.N, "prime": PRIMES % lp.N}
GP = np.array(lp.primes(lp.N))
JUMPS = {"index": np.arange(lp.N), "prime value": GP, "phi(prime value)": GP - 1}
FORMS = [(s, d, g) for s in STREAMS for d in ("plaintext", "ciphertext") for g in JUMPS]
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def prefilter(c: list[int], s: np.ndarray, plain_driven: bool, g: np.ndarray, sign: int) -> np.ndarray:
    """Return the decrypts of the first runes for every start index under the jump rule."""
    j = np.arange(STARTS)
    out = np.empty((STARTS, PRE), dtype=np.int64)
    for i in range(PRE):
        out[:, i] = (c[i] - sign * s[j]) % lp.N
        j = j + 1 + g[out[:, i] if plain_driven else c[i]]
    return out


def decrypt(c: list[int], *, s: np.ndarray, plain_driven: bool, g: np.ndarray, sign: int, start: int, model: lp.NGram):
    """Decrypt a head by skip-aware beam from a start index under the jump rule."""
    beams = [(0.0, start, ())]
    for i, ci in enumerate(c):
        nxt = []
        for sc, j, p in beams:
            r = (ci - sign * int(s[j])) % lp.N
            opts = [(r, j + 1)]
            if i and ci != c[i - 1]:
                q = (ci - sign * int(s[j + 1])) % lp.N
                if (q + sign * int(s[j])) % lp.N == c[i - 1]:
                    opts.append((q, j + 2))
            for x, j2 in opts:
                inc = model.lt[p[-2], p[-1], x] if len(p) >= 2 else model.lu[x]
                nxt.append((sc + float(inc), j2 + int(g[x if plain_driven else ci]), (*p, x)))
        beams = sorted(nxt, key=lambda b: -b[0])[:BEAM]
    sc, _, p = beams[0]
    return sc / len(c), p


def search(c: list[int], form: tuple[str, str, str], model: lp.NGram) -> tuple[float, str]:
    """Search every start of a form with the prefilter and the skip beam."""
    s, plain_driven, g = STREAMS[form[0]], form[1] == "plaintext", JUMPS[form[2]]
    best = (-99.0, "")
    for sign in (1, -1):
        pre = model.score_batch(prefilter(c=c, s=s, plain_driven=plain_driven, g=g, sign=sign))
        for start in np.argsort(-pre)[:TOP]:
            sc, p = decrypt(c=c, s=s, plain_driven=plain_driven, g=g, sign=sign, start=int(start), model=model)
            if sc > best[0]:
                best = (sc, f"sign {sign:+d} start {int(start)} :: {lp.latin(p[:30])}")
    return best


def encipher(plain: list[int], *, form: tuple[str, str, str], start: int, rng: np.random.Generator) -> list[int]:
    """Encipher with the index jumping by 1 plus g of each rune, inserting doublets at the observed rate."""
    s, g = STREAMS[form[0]], JUMPS[form[2]]
    out, j = [], start
    for pr in plain:
        c = (pr + int(s[j])) % lp.N
        if out and c == out[-1] and rng.random() < RATE:
            j += 1
            c = (pr + int(s[j])) % lp.N
        out.append(c)
        j += 1 + int(g[pr if form[1] == "plaintext" else c])
    return out


def _work(item: tuple[tuple[str, str, str], int, list[int], list[int]]) -> tuple:
    form, i, c, cn = item
    real, desc = search(c=c, form=form, model=d2.MODEL)
    null, _ = search(c=cn, form=form, model=d2.MODEL)
    return real, null, " / ".join(form), i, desc


def main() -> None:
    """Run the planted controls and the index-jump search on the heads and copies."""
    rng = np.random.default_rng(232)
    print(f"python {sys.version.split()[0]}; forms {len(FORMS)}; starts {STARTS}; primes {len(PRIMES)}", flush=True)
    ctrl = {}
    for form in FORMS:
        c = encipher(plain=PLAIN[3][: d2.HEAD], form=form, start=1000, rng=rng)
        ctrl[form] = search(c=c, form=form, model=HELD)
        print(f"   control {' / '.join(form)}: {ctrl[form][0]:.3f} {ctrl[form][1]}", flush=True)
    jobs = [(f, i, c, cn) for f in FORMS for i, c, cn in d2.CIPHERS]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(_work, jobs))
    for f in FORMS:
        fr = [r for job, r in zip(jobs, rows, strict=True) if job[0] == f]
        k1.report(label=f"#232 {' / '.join(f)}, skip rule ({len(fr)} searches)", rows=fr, ctrl=ctrl[f][0])


if __name__ == "__main__":
    main()
