"""Roadmap #009: the mixed-alphabet Alberti disk π_c(c) = π_p(p) + k, k stepping by one per rune. Stage 1 runs the
#006.1 fingerprint on simulated variants; stage 2 anneals π_c so π_c(c) − k is monoalphabetic (English IoC) and
solves it on the trigram model, also on difference-permuted ciphertext. #009.4 anneals π on the trigram score.
Usage: lab.py run cicada-liber-primus liber_primus.bounds.other_ciphers.alberti_disk
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import english
from liber_primus.bounds.other_ciphers.primitive_compositions import fingerprint
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.statistics.shared_machinery import first_departure_battery as s1

N = lp.N
HIT = -4.50
HEAD = 200
TEXTS = 200
RESTARTS = 4
SWAPS = 15_000
SUB_SWAPS = 8_000
L4_SWAPS = 4_000
TARGETS = (0.001, 0.002, 0.003, 0.004, 0.005, 0.0066, 0.008)
RATES = (0.10, 0.15, 0.20, 0.25)
UNITS = ("segment", "page", "line", "word")
WORKERS = 12


@dataclass(frozen=True, slots=True)
class Variant:
    family: str  # #009.1 to #009.5
    unit: str = "segment"
    e: int = 0
    s: int = -1
    r: float = 0.0


def variants() -> list[Variant]:
    """Return the Alberti disk variants (L1, L2, L3) to simulate."""
    out = [Variant(family="L1", unit=u) for u in UNITS]
    out += [Variant(family="L2", e=e) for e in range(1, N)]
    return out + [Variant(family="L3", s=s, e=e) for s in range(N) for e in range(1, N)]


@dataclass(frozen=True, slots=True)
class Text:
    c: np.ndarray
    seg: np.ndarray  # segment index 0..S-1 per rune
    pos: np.ndarray  # rune index within its segment
    starts: dict[str, np.ndarray]  # unit name -> unit-start flags


def target() -> Text:
    """Return the unsolved text restricted to segments long enough for the head window."""
    c, lay = s1.unsolved()
    keep = [s for s in np.unique(lay.seg) if (lay.seg == s).sum() >= HEAD]
    m = np.isin(lay.seg, keep)
    seg = np.searchsorted(keep, lay.seg[m])
    first = np.r_[True, seg[1:] != seg[:-1]]
    return Text(
        c=c[m],
        seg=seg,
        pos=positions(first=first),
        starts={
            "segment": first,
            "page": lay.page_start[m] | first,
            "line": lay.line_start[m] | first,
            "word": lay.word_start[m] | first,
        },
    )


def positions(first: np.ndarray) -> np.ndarray:
    """Return each rune position within its segment given segment-start flags."""
    idx = np.arange(len(first))
    return idx - np.maximum.accumulate(np.where(first, idx, 0))


def cumulative_within(flags: np.ndarray, *, first: np.ndarray) -> np.ndarray:
    """Return, per rune, how many flags fell strictly before it in its segment."""
    c = np.cumsum(flags) - flags
    base = np.maximum.accumulate(np.where(first, c, 0))
    return c - base


def key(v: Variant, t: Text, c: np.ndarray) -> np.ndarray:
    """Return the key for ciphertext-set variants; #009.1 resets at its unit, #009.2 and #009.3 add e at events."""
    first = t.starts["segment"]
    if v.family == "L1":
        return positions(first=t.starts[v.unit])
    if v.family == "L2":
        ws = t.starts["word"] & ~first
        return t.pos + v.e * (cumulative_within(flags=ws.astype(np.int64), first=first) + ws)
    return t.pos + v.e * cumulative_within(flags=(c == v.s).astype(np.int64), first=first)


def ioc_y(pic: np.ndarray, *, c: np.ndarray, k: np.ndarray, seg: np.ndarray, nseg: int) -> float:
    """Return the mean per-segment IoC of the ciphertext after the permutation and key shift."""
    y = (pic[c] - k) % N
    cnt = np.bincount(seg * N + y, minlength=nseg * N).reshape(nseg, N).astype(np.float64)
    n = cnt.sum(axis=1)
    return float(((cnt * (cnt - 1)).sum(axis=1) / (n * (n - 1)) * N).mean())


def anneal_ioc(c: np.ndarray, *, k: np.ndarray, seg: np.ndarray, rng: np.random.Generator) -> tuple[float, np.ndarray]:
    """Anneal a cipher alphabet permutation to maximise the shifted-text IoC over restarts."""
    nseg = int(seg.max()) + 1
    best, best_pi = -1.0, np.empty(0, dtype=np.int64)
    for _ in range(RESTARTS):
        pi = rng.permutation(N)
        cur = ioc_y(pic=pi, c=c, k=k, seg=seg, nseg=nseg)
        temp = 0.004
        for _ in range(SWAPS):
            a, b = rng.choice(N, 2, replace=False)
            pi[[a, b]] = pi[[b, a]]
            v = ioc_y(pic=pi, c=c, k=k, seg=seg, nseg=nseg)
            if v >= cur or rng.random() < np.exp((v - cur) / temp):
                cur = v
            else:
                pi[[a, b]] = pi[[b, a]]
            temp = max(temp * 0.9996, 1e-5)
        if cur > best:
            best, best_pi = cur, pi.copy()
    return best, best_pi


def solve_sub(y: np.ndarray, *, model: lp.NGram, rng: np.random.Generator) -> tuple[float, np.ndarray]:
    """Anneal a substitution σ on the whole segment; return the head's score and the plaintext."""
    best, best_p = -99.0, np.empty(0, dtype=np.int64)
    order = np.argsort(-np.bincount(y, minlength=N))
    freq = np.argsort(-np.exp2(model.lu))
    for restart in range(2):
        sig = np.empty(N, dtype=np.int64)
        sig[order] = freq if restart == 0 else rng.permutation(N)
        cur = model.score(sig[y])
        temp = 0.05
        for _ in range(SUB_SWAPS):
            a, b = rng.choice(N, 2, replace=False)
            sig[[a, b]] = sig[[b, a]]
            v = model.score(sig[y])
            if v >= cur or rng.random() < np.exp((v - cur) / temp):
                cur = v
            else:
                sig[[a, b]] = sig[[b, a]]
            temp = max(temp * 0.9993, 1e-4)
        head = model.score(sig[y][:HEAD])
        if head > best:
            best, best_p = head, sig[y]
    return best, best_p


MODEL = lp.NGram([[r for w in ws for r in w] for ws in lp.plain_segments()])
T = target()
_rng = np.random.default_rng(3301)
NULL_C = np.concatenate([np.array(dshuffle(c=T.c[T.seg == s], rng=_rng)) for s in range(int(T.seg.max()) + 1)])


def search(item: tuple[Variant, str, int]) -> tuple:
    """Anneal and solve one variant on the real or null ciphertext and return its best head score."""
    v, tag, seed = item
    rng = np.random.default_rng(seed)
    c = T.c if tag == "real" else NULL_C
    k = key(v=v, t=T, c=c)
    score, pi = anneal_ioc(c=c, k=k, seg=T.seg, rng=rng)
    y = (pi[c] - k) % N
    heads = [solve_sub(y=y[T.seg == s], model=MODEL, rng=rng)[0] for s in range(int(T.seg.max()) + 1)]
    return v, tag, score, max(heads)


def l4_score(pi: np.ndarray, *, heads: np.ndarray, s: int, e: int, model: lp.NGram) -> float:
    """Mean over heads of the best start k0's score, p_i = π⁻¹(π(c_i) − k_i) with k += 1 + e·[p_i = s]."""
    inv = np.argsort(pi)
    k = np.broadcast_to(np.arange(N), (len(heads), N)).copy()
    out = np.empty((len(heads), N, heads.shape[1]), dtype=np.int64)
    pc = pi[heads]
    for i in range(heads.shape[1]):
        p = inv[(pc[:, i, None] - k) % N]
        out[:, :, i] = p
        k += 1 + e * (p == s)
    return float(model.score_batch(out.reshape(-1, heads.shape[1])).reshape(len(heads), N).max(axis=1).mean())


def l4_search(item: tuple[int, int, str, int]) -> tuple:
    """Anneal the L4 index-rune disk on real or null heads and return the best trigram score."""
    s, e, tag, seed = item
    rng = np.random.default_rng(seed)
    c = T.c if tag == "real" else NULL_C
    heads = np.stack([c[T.seg == g][:HEAD] for g in range(int(T.seg.max()) + 1)])
    return s, e, tag, max(l4_anneal(heads=heads, s=s, e=e, model=MODEL, rng=rng) for _ in range(RESTARTS))


def l4_anneal(heads: np.ndarray, *, s: int, e: int, model: lp.NGram, rng: np.random.Generator) -> float:
    """Anneal one permutation on the trigram score of L4-deciphered heads."""
    pi = rng.permutation(N)
    cur = l4_score(pi=pi, heads=heads, s=s, e=e, model=model)
    temp = 0.05
    for _ in range(L4_SWAPS):
        a, b = rng.choice(N, 2, replace=False)
        pi[[a, b]] = pi[[b, a]]
        v = l4_score(pi=pi, heads=heads, s=s, e=e, model=model)
        if v >= cur or rng.random() < np.exp((v - cur) / temp):
            cur = v
        else:
            pi[[a, b]] = pi[[b, a]]
        temp = max(temp * 0.999, 1e-4)
    return cur


def l4_encipher(p: np.ndarray, *, pi: np.ndarray, s: int, e: int, k0: int) -> np.ndarray:
    """Encipher a rune array with the L4 disk, stepping the key an extra e after rune s."""
    inv = np.argsort(pi)
    out, k = np.empty_like(p), k0
    for i, x in enumerate(p):
        out[i] = inv[(pi[x] + k) % N]
        k += 1 + e * (x == s)
    return out


def english_text() -> tuple[np.ndarray, np.ndarray]:
    """Return the English rune stream and its word-start flags."""
    words = english()
    stream = np.array([r for w in words for r in w])
    ws = np.zeros(len(stream), dtype=bool)
    ws[np.cumsum([0] + [len(w) for w in words[:-1]])] = True
    return stream, ws


def step_share(pi: np.ndarray, *, big: np.ndarray) -> float:
    """Return the bigram mass of rune pairs the permutation places one step apart."""
    d = (pi[None, :] - pi[:, None]) % N
    return float(big[d == N - 1].sum())


def pool(big: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """Anneal one π_p per target share of step −1 in π_p(p)."""
    out = []
    for t in TARGETS:
        pi = rng.permutation(N)
        cur = abs(step_share(pi=pi, big=big) - t)
        for _ in range(4000):
            a, b = rng.choice(N, 2, replace=False)
            pi[[a, b]] = pi[[b, a]]
            v = abs(step_share(pi=pi, big=big) - t)
            if v <= cur:
                cur = v
            else:
                pi[[a, b]] = pi[[b, a]]
        out.append(pi.copy())
    return out


def simulate(
    v: Variant, *, p: np.ndarray, ws: np.ndarray, t: Text, pip: np.ndarray, pic: np.ndarray, rng
) -> np.ndarray:
    """Encipher an English window laid out as the target; #009.5 jumps at rate r, #009.1 resets on its words."""
    first = t.starts["segment"]
    starts = dict(t.starts) | {"word": ws | first}
    tt = Text(c=t.c, seg=t.seg, pos=t.pos, starts=starts)
    if v.family == "L5":
        jumps = (rng.random(len(p)) < v.r) & ~first
        k = np.empty(len(p), dtype=np.int64)
        cur = 0
        for i in range(len(p)):
            cur = int(rng.integers(N)) if jumps[i] else (0 if first[i] else cur + 1)
            k[i] = cur
    elif v.family in ("L3", "L4"):
        k = np.empty(len(p), dtype=np.int64)
        inv = np.argsort(pic)
        cur, out = 0, np.empty_like(p)
        for i in range(len(p)):
            cur = 0 if first[i] else cur
            out[i] = inv[(pip[p[i]] + cur) % N]
            cur += 1 + v.e * ((out[i] if v.family == "L3" else p[i]) == v.s)
        return out
    else:
        k = key(v=v, t=tt, c=t.c)
    return np.argsort(pic)[(pip[p] + k) % N]


def stage1_variant(item: tuple[Variant, bool, int]) -> tuple:
    """Fingerprint simulated texts of one variant against the observed unsolved fingerprint."""
    v, same, seed = item
    rng = np.random.default_rng(seed)
    stream, ws_all = english_text()
    big = np.zeros((N, N))
    np.add.at(big, (stream[:-1], stream[1:]), 1)
    big /= big.sum()
    cands = pool(big=big, rng=rng)
    n = len(T.c)
    offs = rng.integers(0, len(stream) - n, size=TEXTS)
    obs_dbl = observed()["doublet share"]
    pair = ~T.starts["segment"][1:]

    def run(pip: np.ndarray, texts: int) -> list[np.ndarray]:
        out = []
        for o in offs[:texts]:
            pic = pip if same else rng.permutation(N)
            out.append(simulate(v=v, p=stream[o : o + n], ws=ws_all[o : o + n], t=T, pip=pip, pic=pic, rng=rng))
        return out

    shares = [np.mean([np.mean((x[1:] == x[:-1])[pair]) for x in run(pip=pip, texts=30)]) for pip in cands]
    pick = int(np.argmin([abs(s - obs_dbl) for s in shares]))
    sims = run(pip=cands[pick], texts=TEXTS)
    fps = [fp_one(c=x, ws=ws_all[o : o + n]) for x, o in zip(sims, offs, strict=True)]
    keys = [k for k in fps[0] if k != "pairs"]
    obs = observed()
    bad = [
        k
        for k in keys
        if not np.percentile([f[k] for f in fps], 2.5) <= obs[k] <= np.percentile([f[k] for f in fps], 97.5)
    ]
    return v, same, TARGETS[pick], float(shares[pick]), bad


def fp_one(c: np.ndarray, *, ws: np.ndarray) -> dict[str, float]:
    """Return the fingerprint of one ciphertext laid out like the unsolved segments."""
    segs = [c[T.seg == s][None, :] for s in range(int(T.seg.max()) + 1)]
    sts = [(ws | T.starts["segment"])[T.seg == s] for s in range(int(T.seg.max()) + 1)]
    return {k: float(x[0]) for k, x in fingerprint(c=segs, starts=sts).items()}


def observed() -> dict[str, float]:
    """Return the fingerprint of the unsolved pages."""
    return fp_one(c=T.c, ws=T.starts["word"])


def controls(rng: np.random.Generator) -> None:
    """Check that the annealer recovers planted L1, L2 and L3 disk ciphers on English."""
    stream, ws = english_text()
    p = stream[: len(T.c)]
    tt = Text(c=T.c, seg=T.seg, pos=T.pos, starts=dict(T.starts) | {"word": ws[: len(T.c)] | T.starts["segment"]})
    for v in (Variant(family="L1", unit="line"), Variant(family="L2", e=7), Variant(family="L3", s=4, e=11)):
        pip, pic = rng.permutation(N), rng.permutation(N)
        c = simulate(v=v, p=p, ws=ws[: len(T.c)], t=T, pip=pip, pic=pic, rng=rng)
        k = key(v=v, t=tt, c=c)
        got, _ = anneal_ioc(c=c, k=k, seg=T.seg, rng=rng)
        true = ioc_y(pic=pic, c=c, k=k, seg=T.seg, nseg=int(T.seg.max()) + 1)
        print(f"control IoC {v}: annealed {got:.3f}, true alphabet {true:.3f}", flush=True)
    plain = [[r for w in ws_ for r in w] for ws_ in lp.plain_segments()]
    model4 = lp.NGram([s for n, s in enumerate(plain) if n != 3])
    seg4 = np.array(plain[3])
    sub = rng.permutation(N)
    sc, _ = solve_sub(y=sub[seg4], model=model4, rng=rng)
    print(f"control substitution: segment 4 under a random substitution solves to {sc:.3f} (line {HIT})", flush=True)
    pi = rng.permutation(N)
    c4 = l4_encipher(p=seg4, pi=pi, s=18, e=5, k0=0)
    true4 = l4_score(pi=pi, heads=c4[None, :HEAD], s=18, e=5, model=model4)
    got4 = max(l4_anneal(heads=c4[None, :HEAD], s=18, e=5, model=model4, rng=rng) for _ in range(RESTARTS))
    print(
        f"control L4: segment 4 under L4 (s=18, e=5): annealed {got4:.3f}, true π {true4:.3f} (line {HIT})", flush=True
    )


def main() -> None:
    """Run the controls, the stage 1 fingerprints and the stage 2 and L4 annealing searches."""
    rng = np.random.default_rng(29)
    nseg = int(T.seg.max()) + 1
    print(f"python {sys.version.split()[0]}; target runes {len(T.c)} in {nseg} segments of {HEAD}+ runes", flush=True)
    controls(rng=rng)
    st1 = [Variant(family="L1", unit="segment")] + [Variant(family="L2", e=e) for e in (1, 7, 14, 28)]
    st1 += [Variant(family="L3", s=s, e=e) for s, e in rng.integers(1, N, size=(6, 2))]
    st1 += [Variant(family="L5", r=r) for r in RATES]
    items = [(v, same, 100 + n) for n, v in enumerate(st1) for same in (False, True)]
    with ProcessPoolExecutor(WORKERS) as ex:
        for v, same, tgt, share, bad in ex.map(stage1_variant, items):
            alpha = "π_c = π_p" if same else "π_c random"
            print(
                f"stage 1 {v} ({alpha}): π_p target {tgt}, doublet {share:.4f}; fails {bad or 'nothing (SURVIVES)'}",
                flush=True,
            )
        vs = variants()
        jobs = [(v, tag, 1000 + n) for n, v in enumerate(vs) for tag in ("real", "null")]
        res = list(ex.map(search, jobs, chunksize=4))
        real = [r for r in res if r[1] == "real"]
        null = [r for r in res if r[1] == "null"]
        ioc_null = max(r[2] for r in null)
        sub_null = max(r[3] for r in null)
        print(f"stage 2: {len(vs)} variants; null max IoC {ioc_null:.3f}, null best solved head {sub_null:.3f}")
        print(
            f"         real max IoC {max(r[2] for r in real):.3f}, real best solved head {max(r[3] for r in real):.3f}"
        )
        for r in sorted(real, key=lambda r: -r[2])[:8]:
            print(f"   {r[0]}: IoC {r[2]:.3f}, solved head {r[3]:.3f}")
        hits = [r for r in real if r[2] > ioc_null and r[3] >= HIT and r[3] > sub_null]
        print(f"stage 2 hits: {len(hits)} {[str(h[0]) for h in hits]}", flush=True)
        l4 = [(s, e, tag, 5000 + 29 * s + e) for s in range(N) for e in range(1, N) for tag in ("real", "null")]
        out = list(ex.map(l4_search, l4, chunksize=8))
    r4 = [o for o in out if o[2] == "real"]
    n4 = [o for o in out if o[2] == "null"]
    nmax = max(o[3] for o in n4)
    best = max(r4, key=lambda o: o[3])
    print(f"L4: {len(r4)} settings; real max {best[3]:.3f} at s={best[0]} e={best[1]}, null max {nmax:.3f}")
    print(f"L4 hits: {sum(o[3] >= HIT and o[3] > nmax for o in r4)}")


if __name__ == "__main__":
    main()
