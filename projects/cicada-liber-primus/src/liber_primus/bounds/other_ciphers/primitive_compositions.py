"""Roadmap #006.1: text-dependent compositions of 3301's shown primitives. Each variant enciphers 200 English windows
cut to the unsolved segments' lengths and survives only if every observed fingerprint value lies in its simulated
2.5–97.5% range. Every variant is then decrypted on the unsolved pages and a difference-permuted copy (rule -4.50).
Usage: lab.py run cicada-liber-primus liber_primus.bounds.other_ciphers.primitive_compositions
"""

import re
import sys
from dataclasses import dataclass

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

BOOK = lp.RAW / "gutenberg" / "pg1342.txt"
TEXTS = 200
HIT = -4.50
PRIMES = np.array(lp.primes(lp.N))
G = {"prime": PRIMES % lp.N, "phi(prime)": (PRIMES - 1) % lp.N}
G |= {f"{a}x+{b}": (a * np.arange(lp.N) + b) % lp.N for a in range(1, lp.N) for b in range(lp.N)}
KEYS = ("0", "DIVINITY", "FIRFUMFERENFE", "primes", "phi(primes)")  # FIRFUMFERENFE is the C → F form 3301 used


@dataclass(frozen=True, slots=True)
class Variant:
    family: str  # autokey, signflip or wordshift
    x: str  # p or c: which previous rune (or word) drives the step
    g: str
    key: str


def key_array(name: str, *, n: int) -> np.ndarray:
    """Return the named key stream (zero, primes, totients and so on) reduced mod 29."""
    if name == "0":
        return np.zeros(n, dtype=np.int64)
    if name == "primes":
        return np.array(lp.primes(n)) % lp.N
    if name == "phi(primes)":
        return (np.array(lp.primes(n)) - 1) % lp.N
    k = np.array(runes(name))
    return np.resize(k, n)


def variants() -> list[Variant]:
    """Return every primitive composition variant (autokey, sign flip and others) to test."""
    out = [Variant(family="autokey", x=x, g=g, key=k) for x in ("p", "c") for g in G for k in KEYS]
    out += [
        Variant(family="signflip", x=x, g=h, key=k)
        for x in ("p", "c")
        for h in ("index", "prime", "phi(prime)")
        for k in KEYS[1:]
    ]
    return out + [Variant(family="wordshift", x=x, g="prime sum", key=k) for x in ("p", "c") for k in KEYS]


def parity_table(h: str) -> np.ndarray:
    """Return the plus or minus one sign table by value parity for an index, prime or totient alphabet."""
    v = {"index": np.arange(lp.N), "prime": PRIMES, "phi(prime)": PRIMES - 1}[h]
    return np.where(v % 2 == 0, 1, -1)


def encipher(v: Variant, *, p: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Encipher (texts, n) plaintext; starts marks word starts; the key and the previous rune reset per segment."""
    n = p.shape[1]
    k = key_array(name=v.key, n=n)
    if v.family == "wordshift":
        c = np.empty_like(p)
        prev_sum = np.zeros(p.shape[0], dtype=np.int64)
        cur = np.zeros(p.shape[0], dtype=np.int64)
        for i in range(n):
            if starts[i] and i:
                prev_sum, cur = cur, np.zeros_like(cur)
            c[:, i] = (p[:, i] + k[i] + prev_sum) % lp.N
            cur = cur + PRIMES[(p if v.x == "p" else c)[:, i]]
        return c
    if v.family == "signflip":
        s = parity_table(h=v.g)
        c = np.empty_like(p)
        prev = np.zeros(p.shape[0], dtype=np.int64)
        for i in range(n):
            c[:, i] = (p[:, i] + s[prev] * k[i]) % lp.N
            prev = (p if v.x == "p" else c)[:, i]
        return c
    g = G[v.g]
    if v.x == "p":
        prev = np.concatenate([np.zeros((p.shape[0], 1), dtype=np.int64), p[:, :-1]], axis=1)
        return (p + k + g[prev]) % lp.N
    c = np.empty_like(p)
    prev = np.zeros(p.shape[0], dtype=np.int64)
    for i in range(n):
        prev = c[:, i] = (p[:, i] + k[i] + g[prev]) % lp.N
    return c


def autokey_c_shares(key: str, *, plain: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Return each g's per-text doublet share under c_i = p_i + k_i + g(c_(i-1)), all g run as one batch."""
    names = list(G)
    tab = np.stack([G[g] for g in names])[:, None, :]
    rows = np.arange(len(names))[:, None]
    hits = np.zeros((len(names), TEXTS))
    total = 0
    for p in plain:
        k = key_array(name=key, n=p.shape[1])
        prev = np.zeros((len(names), TEXTS), dtype=np.int64)
        for i in range(p.shape[1]):
            cur = (p[None, :, i] + k[i] + tab[rows, 0, prev]) % lp.N
            if i:
                hits += cur == prev
            prev = cur
        total += p.shape[1] - 1
    return {g: hits[n] / total for n, g in enumerate(names)}


def autokey_p_decipher(key: str, *, c: np.ndarray) -> np.ndarray:
    """Return (g, n) plaintexts under p_i = c_i - k_i - g(p_(i-1)), all g at once."""
    tab = np.stack([G[g] for g in G])
    rows = np.arange(len(tab))
    k = key_array(name=key, n=len(c))
    out = np.empty((len(tab), len(c)), dtype=np.int64)
    prev = np.zeros(len(tab), dtype=np.int64)
    for i in range(len(c)):
        prev = out[:, i] = (c[i] - k[i] - tab[rows, prev]) % lp.N
    return out


def decipher(v: Variant, *, c: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Decrypt a ciphertext under one composition variant."""
    n = len(c)
    k = key_array(name=v.key, n=n)
    if v.family == "autokey" and v.x == "c":
        prev = np.r_[0, c[:-1]]
        return (c - k - G[v.g][prev]) % lp.N
    p = np.empty_like(c)
    prev, prev_sum, cur = 0, 0, 0
    for i in range(n):
        if v.family == "wordshift":
            if starts[i] and i:
                prev_sum, cur = cur, 0
            p[i] = (c[i] - k[i] - prev_sum) % lp.N
            cur += int(PRIMES[(p if v.x == "p" else c)[i]])
        elif v.family == "signflip":
            p[i] = (c[i] - parity_table(h=v.g)[prev] * k[i]) % lp.N
            prev = int((p if v.x == "p" else c)[i])
        else:
            p[i] = (c[i] - k[i] - G[v.g][prev]) % lp.N
            prev = int(p[i])
    return p


def fingerprint(c: list[np.ndarray], *, starts: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Return the eight fingerprint statistics for (texts, n) ciphertext segments, one value per text."""
    pairs = [(s[:, 1:] == s[:, :-1]) for s in c]
    dbl = np.concatenate(pairs, axis=1)
    npairs = dbl.shape[1]
    rate = dbl.mean(axis=1)
    seg_n = np.array([q.shape[1] for q in pairs])
    seg_d = np.stack([q.sum(axis=1) for q in pairs], axis=1)
    exp = rate[:, None] * seg_n[None, :]
    chi_seg = (((seg_d - exp) ** 2) / np.maximum(exp, 1e-9)).sum(axis=1)
    flat = np.concatenate(c, axis=1)
    freq = np.stack([np.bincount(r, minlength=lp.N) for r in flat]) / flat.shape[1]
    q = (freq**2).sum(axis=1)
    lagz = []
    for lag in range(2, 61):
        m = np.concatenate([s[:, lag:] == s[:, :-lag] for s in c], axis=1)
        e = q * m.shape[1]
        lagz.append((m.sum(axis=1) - e) / np.sqrt(e * (1 - q)))
    lagz = np.stack(lagz, axis=1)
    inside = np.concatenate([~st[1:] for st in starts])
    a = np.concatenate([s[:, :-1] for s in c], axis=1)
    dvals = np.stack([np.bincount(a[t][dbl[t]], minlength=lp.N) for t in range(len(a))])
    dn = dvals.sum(axis=1, keepdims=True)
    e = np.maximum(dn * freq, 1e-9)
    diffs = np.concatenate([(s[:, 1:] - s[:, :-1]) % lp.N for s in c], axis=1)
    dh = np.stack([np.bincount(r, minlength=lp.N)[1:] for r in diffs])
    em = dh.mean(axis=1, keepdims=True)
    col = []
    for period in range(1, 31):
        vals = []
        for t in range(len(flat)):
            cols = [flat[t, j::period] for j in range(period)]
            vals.append(np.mean([lp.ioc(x) for x in cols]))
        col.append(vals)
    col = np.abs(np.array(col).T - 1).max(axis=1)
    big = np.stack([np.bincount(r[:-1] * lp.N + r[1:], minlength=lp.N**2) for r in flat])
    nb = big.sum(axis=1)
    return {
        "doublet share": rate,
        "per-segment chi-square": chi_seg,
        "lag 2-60 z mean": lagz.mean(axis=1),
        "lag 2-60 z sd": lagz.std(axis=1),
        "doublet rate inside words": dbl[:, inside].mean(axis=1),
        "doublet rate across words": dbl[:, ~inside].mean(axis=1),
        "doublet-rune chi-square": ((dvals - e) ** 2 / e).sum(axis=1),
        "non-zero step chi-square": ((dh - em) ** 2 / em).sum(axis=1),
        "column IoC max |ratio - 1|": col,
        "bigram IoC": (big * (big - 1)).sum(axis=1) / (nb * (nb - 1)) * lp.N**2,
    } | {"pairs": np.full(len(rate), npairs)}


def english_windows(lengths: list[int], *, rng: np.random.Generator) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Cut English rune windows to the given segment lengths with word-start flags."""
    text = BOOK.read_text(encoding="utf-8")
    body = text[text.index("*** START") : text.index("*** END")].upper()
    words = [runes(w) for w in re.findall(r"[A-Z]+", body[body.index("\n") :])]
    stream = np.array([r for w in words for r in w])
    start = np.zeros(len(stream), dtype=bool)
    start[np.cumsum([0] + [len(w) for w in words[:-1]])] = True
    total = sum(lengths)
    offs = rng.integers(0, len(stream) - total, size=TEXTS)
    segs, sts, at = [], [], 0
    for n in lengths:
        idx = offs[:, None] + at + np.arange(n)[None, :]
        segs.append(stream[idx])
        sts.append(
            start[offs[0] + at + np.arange(n)]
        )  # word starts follow the first window; only #006.1's wordshift uses them
        at += n
    return segs, sts


def main() -> None:
    """Fingerprint every variant on English windows and decrypt the unsolved pages under each."""
    rng = np.random.default_rng(3301)
    segs = lp.segments()
    obs_c = [np.array([r for w in segs[i][0] for r in w]) for i in lp.UNSOLVED]
    obs_st = []
    for i in lp.UNSOLVED:
        st = np.concatenate([[True] + [False] * (len(w) - 1) for w in segs[i][0]]).astype(bool)
        obs_st.append(st)
    lengths = [len(s) for s in obs_c]
    obs = {k: float(v[0]) for k, v in fingerprint(c=[s[None, :] for s in obs_c], starts=obs_st).items()}
    print(f"python {sys.version.split()[0]}; unsolved runes {sum(lengths)} in {len(lengths)} segments; texts {TEXTS}")
    print("observed fingerprint:", {k: round(v, 4) for k, v in obs.items()})
    plain, sts = english_windows(lengths=lengths, rng=rng)
    vs = variants()
    print(f"variants: {len(vs)} (autokey {sum(v.family == 'autokey' for v in vs)}, others the sign and word families)")

    survivors, failed_on = [], {}
    batched = {k: autokey_c_shares(key=k, plain=plain) for k in KEYS}
    for v in vs:
        if v.family == "autokey" and v.x == "c":
            d = batched[v.key][v.g]
        else:
            c = [encipher(v=v, p=p, starts=st) for p, st in zip(plain, sts, strict=True)]
            d = np.concatenate([s[:, 1:] == s[:, :-1] for s in c], axis=1).mean(axis=1)
        lo, hi = np.percentile(d, [2.5, 97.5])
        if not lo <= obs["doublet share"] <= hi:
            failed_on["doublet share"] = failed_on.get("doublet share", 0) + 1
            continue
        c = [encipher(v=v, p=p, starts=st) for p, st in zip(plain, sts, strict=True)]
        fp = fingerprint(c=c, starts=sts)
        bad = [k for k in fp if k != "pairs" and not np.percentile(fp[k], 2.5) <= obs[k] <= np.percentile(fp[k], 97.5)]
        if bad:
            failed_on[bad[0]] = failed_on.get(bad[0], 0) + 1
            print(f"   {v} passes the doublet share (range {lo:.4f}–{hi:.4f}) but fails {bad}", flush=True)
        else:
            survivors.append(v)
            print(f"   SURVIVOR {v}", flush=True)
    print(f"filter: {len(survivors)} survivors of {len(vs)}; first failed statistic counts {failed_on}")

    plain_segs = [np.array([r for w in ws for r in w]) for ws in lp.plain_segments()]
    model = lp.NGram([list(s) for s in plain_segs])
    ctrl_model = lp.NGram([list(s) for n, s in enumerate(plain_segs) if n != 3])
    ctrl_v = Variant(family="autokey", x="c", g="7x+3", key="primes")
    ctrl_st = np.zeros(len(plain_segs[3]), dtype=bool)
    ctrl_c = encipher(v=ctrl_v, p=plain_segs[3][None, :], starts=ctrl_st)[0]
    ctrl = ctrl_model.score(decipher(v=ctrl_v, c=ctrl_c, starts=ctrl_st))
    print(f"control: segment 4 under {ctrl_v} decrypts to {ctrl:.3f}; reaches the hit line: {ctrl >= HIT}")

    keep = [n for n, s in enumerate(obs_c) if len(s) >= 200]  # as in #004.2: a 9-rune segment scores high by chance
    dec_c, dec_st = [obs_c[n] for n in keep], [obs_st[n] for n in keep]
    nulls = [np.array(dshuffle(c=s, rng=rng)) for s in dec_c]
    rows = []
    best = {}
    for k in KEYS:
        for tag, cs in (("real", dec_c), ("null", nulls)):
            sc = np.max([model.score_batch(autokey_p_decipher(key=k, c=s)) for s in cs], axis=0)
            for g, x in zip(G, sc, strict=True):
                best[(tag, Variant(family="autokey", x="p", g=g, key=k))] = float(x)
    for v in vs:
        if (("real", v)) in best:
            rows.append((best[("real", v)], best[("null", v)], v))
            continue
        real = max(model.score(decipher(v=v, c=s, starts=st)) for s, st in zip(dec_c, dec_st, strict=True))
        null = max(model.score(decipher(v=v, c=s, starts=st)) for s, st in zip(nulls, dec_st, strict=True))
        rows.append((real, null, v))
    real = np.array([r[0] for r in rows])
    null = np.array([r[1] for r in rows])
    print(
        f"all variants decrypted: real max {real.max():.3f}, null max {null.max():.3f}; real hits {int((real >= HIT).sum())}"
        f", null hits {int((null >= HIT).sum())}"
    )
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[2]}")
    for v in survivors:
        r = next(x for x in rows if x[2] == v)
        print(f"   survivor {v}: real {r[0]:.3f}, null {r[1]:.3f} → {'HIT' if r[0] >= HIT > null.max() else 'no hit'}")


if __name__ == "__main__":
    main()
