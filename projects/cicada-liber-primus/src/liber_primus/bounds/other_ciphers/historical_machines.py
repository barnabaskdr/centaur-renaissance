"""Roadmap #021.1–#021.5a: doublet-avoiding historical machines on runes: a filler rune (#021.1), Wheatstone-Wadsworth
(#021.2), Chaocipher (#021.3), a crypt(1)-shaped rotor (#021.4), each through the #006.1 fingerprint on Pride and
Prejudice windows, and #021.5a the F and U shares an exponentiation cipher keeps.
Usage: lab.py run cicada-liber-primus liber_primus.bounds.other_ciphers.historical_machines
"""

import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.other_ciphers import primitive_compositions as e1
from liber_primus.core import gematria as lp
from liber_primus.core.cipher_family_search import known_plain
from liber_primus.statistics.lag_and_period_scans import within_word_lag_matches as t27b

N = lp.N
BLANK = N  # the Wheatstone outer ring's extra position, used at word breaks
NADIR = N // 2
KEYWORDS = ("DIVINITY", "FIRFUMFERENFE")
CHAINS = 200


def mixed(word: str) -> list[int]:
    """Return a keyword-mixed rune alphabet: the keyword's runes once each, then the rest in GP order."""
    seen = list(dict.fromkeys(e1.runes(word)))
    return seen + [r for r in range(N) if r not in seen]


def windows(lengths: list[int], rng: np.random.Generator) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return #006.1's English windows with a word-start mask per text, not only the first's."""
    text = e1.BOOK.read_text(encoding="utf-8")
    body = text[text.index("*** START") : text.index("*** END")].upper()
    words = [e1.runes(w) for w in re.findall(r"[A-Z]+", body[body.index("\n") :])]
    words = [w for w in words if w]
    stream = np.array([r for w in words for r in w])
    start = np.zeros(len(stream), dtype=bool)
    start[np.cumsum([0] + [len(w) for w in words[:-1]])] = True
    offs = rng.integers(0, len(stream) - sum(lengths), size=e1.TEXTS)
    segs, sts, at = [], [], 0
    for n in lengths:
        idx = offs[:, None] + at + np.arange(n)[None, :]
        segs.append(stream[idx])
        sts.append(start[idx])
        at += n
    return segs, sts


def wheatstone(p: np.ndarray, *, st: np.ndarray, inner: list[int], blank: bool) -> np.ndarray:
    """Encipher runes on a Wheatstone-Wadsworth cryptograph, optionally with a blank at word starts."""
    o = t = 0
    out = np.empty(len(p), int)
    for i, x in enumerate(p):
        if blank and st[i] and i:
            s = (BLANK - o) % (N + 1) or N + 1
            o, t = BLANK, t + s
        s = (int(x) - o) % (N + 1) or N + 1
        o, t = int(x), t + s
        out[i] = inner[t % N]
    return out


def chaocipher(p: np.ndarray, *, left: list[int], right: list[int]) -> np.ndarray:
    """Encipher runes with Chaocipher left and right alphabets."""
    lt, rt = list(left), list(right)
    out = np.empty(len(p), int)
    for i, x in enumerate(p):
        j = rt.index(int(x))
        out[i] = lt[j]
        lt = lt[j:] + lt[:j]
        lt.insert(NADIR, lt.pop(1))
        rt = rt[j + 1 :] + rt[: j + 1]
        rt.insert(NADIR, rt.pop(2))
    return out


def rotor(p: np.ndarray, *, t1: np.ndarray, t3: np.ndarray) -> np.ndarray:
    """Encipher as crypt(1) does: rotor t1, reflector t3, inverse rotor, with two counters stepping."""
    t2 = np.argsort(t1)
    i = np.arange(len(p))
    n1, n2 = i % N, (i // N) % N
    return (t2[(t3[(t1[(p + n1) % N] + n2) % N] - n2) % N] - n1) % N


def reflector(rng: np.random.Generator) -> np.ndarray:
    """Return an involution on 29 runes; an odd alphabet forces exactly one fixed point."""
    order = rng.permutation(N)
    t3 = np.arange(N)
    for a, b in zip(order[1::2], order[2::2], strict=True):
        t3[a], t3[b] = b, a
    return t3


def _sim(job: tuple[str, int, tuple]) -> tuple[str, int, np.ndarray]:
    name, seg, args = job
    plain, sts = SIM_INPUT
    p, st = plain[seg], sts[seg]
    if name.startswith("Z2"):
        inner, blank = args
        c = np.stack([wheatstone(p=p[t], st=st[t], inner=inner, blank=blank) for t in range(len(p))])
    elif name.startswith("Z3"):
        c = np.stack([chaocipher(p=p[t], left=args[0], right=args[1]) for t in range(len(p))])
    else:
        c = np.stack([rotor(p=p[t], t1=args[0], t3=args[1]) for t in range(len(p))])
    return name, seg, c


SIM_INPUT: tuple[list[np.ndarray], list[np.ndarray]] = ([], [])


def _init(plain: list[np.ndarray], sts: list[np.ndarray]) -> None:
    global SIM_INPUT
    SIM_INPUT = (plain, sts)


def machines(rng: np.random.Generator) -> dict[str, tuple]:
    """Return the named machine configurations to simulate."""
    out: dict[str, tuple] = {}
    inners = {"GP": list(range(N)), "reversed": list(range(N))[::-1]}
    inners |= {w: mixed(w) for w in KEYWORDS} | {"random": rng.permutation(N).tolist()}
    for name, inner in inners.items():
        for blank in (False, True):
            out[f"Z2 inner {name}, {'blank at word breaks' if blank else 'letters only'}"] = (inner, blank)
    gp = list(range(N))
    pairs = {"GP / GP": (gp, gp), "GP / reversed": (gp, gp[::-1])}
    pairs |= {f"random pair {s}": (rng.permutation(N).tolist(), rng.permutation(N).tolist()) for s in range(3)}
    pairs |= {w: (mixed(w), gp) for w in KEYWORDS}
    out |= {f"Z3 Chaocipher {k}": v for k, v in pairs.items()}
    for s in range(3):
        out[f"Z4 rotor and reflector, wiring {s}"] = (rng.permutation(N), reflector(rng))
        out[f"Z4 rotor, no reflector, wiring {s}"] = (rng.permutation(N), rng.permutation(N))
    return out


def observed() -> tuple[list[np.ndarray], list[np.ndarray], dict[str, float]]:
    """Return the unsolved ciphertext, word-start flags and their fingerprint."""
    segs = lp.segments()
    c = [np.array([r for w in segs[i][0] for r in w]) for i in lp.UNSOLVED]
    st = [np.concatenate([[True] + [False] * (len(w) - 1) for w in segs[i][0]]).astype(bool) for i in lp.UNSOLVED]
    fp = e1.fingerprint(c=[s[None, :] for s in c], starts=st)
    return c, st, {k: float(v[0]) for k, v in fp.items()}


def z1(c: list[np.ndarray], rng: np.random.Generator) -> None:
    """Compare the unsolved lag-2 a·X·a rune distribution with simulated chains."""

    def triples(s: np.ndarray) -> np.ndarray:
        hit = (s[:-2] == s[2:]) & (s[1:-1] != s[:-2])
        return s[1:-1][hit]

    flat = np.concatenate(c)
    q = np.bincount(flat, minlength=N) / len(flat)
    obs = np.bincount(np.concatenate([triples(s) for s in c]), minlength=N)
    sims = [t27b.simulate(q=q, n=len(s), rng=rng)[:CHAINS] for s in c if len(s) > 2]
    sim = np.stack([np.bincount(np.concatenate([triples(x[t]) for x in sims]), minlength=N) for t in range(CHAINS)])
    p = float((sim.sum(axis=1) >= obs.sum()).mean())
    excess = obs - sim.mean(axis=0)
    top = int(np.argmax(excess))
    share = excess[top] / max(excess[excess > 0].sum(), 1e-9)
    print(
        f"Z1 a·X·a at lag 2 in {len(flat)} unsolved runes: {obs.sum()} against chains {sim.sum(axis=1).mean():.1f} "
        f"(sd {sim.sum(axis=1).std():.1f}); upper p {p:.3f}; top middle rune {lp.LATIN[top]} carries {share:.2f} of the "
        f"positive excess; pass {p < 0.01 and share > 1 / 3}"
    )


def z4_self(segs: list) -> None:
    """Print how often each solved segment ciphertext equals its plaintext."""
    for i in (0, 1, 3, 5, 16):
        c = np.array([r for w in segs[i][0] for r in w])
        p = np.array(known_plain(segs, i=i))
        n = min(len(c), len(p))
        print(f"Z4 self-encipherment, solved segment {i} ({lp.KNOWN[i].name}): c = p at {np.mean(c[:n] == p[:n]):.4f}")


def z5a(c: list[np.ndarray]) -> None:
    """Print the F and U shares in the ciphertext, solved plaintext and a uniform source."""
    flat = np.concatenate(c)
    plain = np.concatenate([np.array([r for w in ws for r in w]) for ws in lp.plain_segments()])
    for r in (lp.F, 1):
        print(
            f"Z5a {lp.LATIN[r]}: ciphertext share {np.mean(flat == r):.4f}, solved plaintext {np.mean(plain == r):.4f}, "
            f"uniform {1 / N:.4f}"
        )


def main() -> None:
    """Run the filler, Wheatstone, Chaocipher, rotor and exponentiation checks."""
    rng = np.random.default_rng(3301)
    segs = lp.segments()
    c, _st, obs = observed()
    lengths = [len(s) for s in c]
    print(f"python {sys.version.split()[0]}; unsolved runes {sum(lengths)}; texts {e1.TEXTS}")
    z1(c=c, rng=rng)
    z4_self(segs=segs)
    z5a(c=c)
    plain, sts = windows(lengths=lengths, rng=rng)
    ms = machines(rng)
    jobs = [(name, n, args) for name, args in ms.items() for n in range(len(lengths))]
    out: dict[str, list] = {name: [None] * len(lengths) for name in ms}
    with ProcessPoolExecutor(max_workers=12, initializer=_init, initargs=(plain, sts)) as pool:
        for name, n, cc in pool.map(_sim, jobs):
            out[name][n] = cc
    print("fingerprint filter (observed value inside each statistic's 2.5-97.5% range)")
    for name, cs in out.items():
        fp = e1.fingerprint(c=cs, starts=[s[0] for s in sts])  # #006.1's convention: the first text's word starts
        bad = [k for k in fp if k != "pairs" and not np.percentile(fp[k], 2.5) <= obs[k] <= np.percentile(fp[k], 97.5)]
        d = fp["doublet share"]
        print(
            f"   {name}: doublet share {d.mean():.4f} (observed {obs['doublet share']:.4f}); "
            f"{'SURVIVOR' if not bad else 'fails ' + ', '.join(bad)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
