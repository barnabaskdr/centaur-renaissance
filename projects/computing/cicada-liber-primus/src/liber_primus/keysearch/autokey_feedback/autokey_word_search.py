"""Roadmap #091: a named stream as an autokey table, k_i = s(x_(i-1) + o) with x the previous plaintext or ciphertext
rune, and one stream value per word, k = s(j + o) for word j. Every offset below 4,096, three forms, on each
unsolved segment's first 200 runes, decrypted deterministically. Shared rule, trials clause per part, two controls.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.autokey_feedback.autokey_word_search
"""

import sys

import numpy as np

from liber_primus.bounds.additive_keys import key_difference as keydiff
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

HEAD = 200
OFFS = np.arange(4_096)
HIT = -4.50
# plaintext = sign * c - ks * key, so c = p + k, c = p - k and c = k - p
FORMS = {"c = p + k": (1, 1), "c = p - k": (1, -1), "c = k - p": (-1, -1)}


def autokey(c: np.ndarray, *, s: np.ndarray, x: str, sign: int, ks: int) -> np.ndarray:
    """Return the (offsets, runes) plaintexts under k_i = s(x_(i-1) + o), with x_(-1) = 0."""
    if x == "c":
        prev = np.r_[0, c[:-1]]
        return (sign * c[None, :] - ks * s[prev[None, :] + OFFS[:, None]]) % lp.N
    p = np.zeros((len(OFFS), len(c)), dtype=np.int64)
    prev = np.zeros(len(OFFS), dtype=np.int64)
    for t in range(len(c)):
        p[:, t] = (sign * c[t] - ks * s[prev + OFFS]) % lp.N
        prev = p[:, t]
    return p


def per_word(c: np.ndarray, *, widx: np.ndarray, s: np.ndarray, sign: int, ks: int) -> np.ndarray:
    """Return the decrypts for every offset with one stream value per word."""
    return (sign * c[None, :] - ks * s[widx[None, :] + OFFS[:, None]]) % lp.N


def best(plains: dict[str, np.ndarray], model: lp.NGram) -> tuple[float, str]:
    """Return the best model score and label among candidate decrypts."""
    out = (-99.0, "")
    for label, p in plains.items():
        sc = model.score_batch(p)
        j = int(np.argmax(sc))
        if sc[j] > out[0]:
            out = (float(sc[j]), f"{label} offset {j} :: {lp.latin(list(p[j][:30]))}")
    return out


def search_autokey(c: np.ndarray, *, s: np.ndarray, x: str, model: lp.NGram) -> tuple[float, str]:
    """Return the best autokey decrypt over the three forms for a stream."""
    return best({f: autokey(c=c, s=s, x=x, sign=sg, ks=ks) for f, (sg, ks) in FORMS.items()}, model=model)


def search_words(c: np.ndarray, *, widx: np.ndarray, s: np.ndarray, model: lp.NGram) -> tuple[float, str]:
    """Return the best per-word decrypt over the three forms for a stream."""
    return best({f: per_word(c=c, widx=widx, s=s, sign=sg, ks=ks) for f, (sg, ks) in FORMS.items()}, model=model)


def head(words: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """Return the first HEAD runes of a segment and their word indices."""
    runes = [r for w in words for r in w][:HEAD]
    widx = [j for j, w in enumerate(words) for _ in w][:HEAD]
    return np.array(runes, dtype=np.int64), np.array(widx, dtype=np.int64)


def controls(ks: dict[str, np.ndarray]) -> None:
    """Plant autokey and per-word controls and check the search recovers them."""
    plain = lp.plain_segments()
    model = lp.NGram([[r for w in ws for r in w] for n, ws in enumerate(plain) if n != 3])
    p, widx = head(words=plain[3])
    s, prev, c = ks["phi(primes)"], 0, []
    for r in p:
        c.append(int((r + s[prev + 1234]) % lp.N))
        prev = int(r)
    sc, desc = search_autokey(c=np.array(c), s=s, x="p", model=model)
    print(f"control autokey phi(primes) on p, offset 1234: {sc:.3f} ({desc[:40]}); hit {sc >= HIT}")
    c = (p + ks["Fibonacci"][widx + 777]) % lp.N
    sc, desc = search_words(c=c, widx=widx, s=ks["Fibonacci"], model=model)
    print(f"control per-word Fibonacci, offset 777: {sc:.3f} ({desc[:40]}); hit {sc >= HIT}", flush=True)


def report(label: str, *, rows: list[tuple]) -> None:
    """Print the real and null maxima and the hits for one part with the trials clause."""
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(
        f"#091 {label}: searches {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}; "
        f"real hits {int((real >= HIT).sum())}, null hits {int((null >= HIT).sum())}; "
        f"trials clause (real max > null max): {real.max() > null.max()}"
    )
    for r in sorted(rows, reverse=True)[:4]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[2]} | segment {r[3]} {r[4]}")


def main() -> None:
    """Run the controls, then the autokey and per-word searches on the unsolved segments and nulls."""
    rng = np.random.default_rng(3301)
    segs = lp.segments()
    model = lp.NGram([[r for w in ws for r in w] for ws in lp.plain_segments()])
    ks = {name: np.array(seq, dtype=np.int64) % lp.N for name, seq in keydiff.families().items()}
    print(f"python {sys.version.split()[0]}; streams {len(ks)}; offsets {len(OFFS)}; forms {len(FORMS)}")
    controls(ks=ks)
    auto, words = [], []
    for i in lp.UNSOLVED:
        c, widx = head(words=segs[i][0])
        if len(c) < HEAD:
            continue
        cn = np.array(dshuffle(c=c, rng=rng), dtype=np.int64)
        for name, s in ks.items():
            for x in ("p", "c"):
                real, desc = search_autokey(c=c, s=s, x=x, model=model)
                null, _ = search_autokey(c=cn, s=s, x=x, model=model)
                auto.append((real, null, f"{name} on {x}", i, desc))
            real, desc = search_words(c=c, widx=widx, s=s, model=model)
            null, _ = search_words(c=cn, widx=widx, s=s, model=model)
            words.append((real, null, name, i, desc))
    report(label="stream autokey", rows=auto)
    report(label="per-word stream", rows=words)


if __name__ == "__main__":
    main()
