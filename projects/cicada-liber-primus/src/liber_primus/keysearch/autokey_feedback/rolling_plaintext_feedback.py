"""Round #438: rolling plaintext feedback s_i = g·s_(i−1) + p_i, g 2 to 28, either sent as c = s + k or mixed in as c =
p + k + s_(i−1), k from #344's streams. A greedy one-path pass over the first runes picks offsets and starting
states, then a skip beam reads the heads. Skips advance the key and leave the state alone.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.autokey_feedback.rolling_plaintext_feedback
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines.outside_key_sources import report
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

N, SKIP, PLANTS = lp.N, 0.81, 10
PRE, TOP, WIDTH = 40, 16, 4
FORMS = ("sent state", "state mixed in")
GAINS = range(2, 29)


@njit(cache=True)
def beam(c, k, off, s0, g, sign, form, width, lt, lu):
    """Scores c under one key offset and starting state; a skip needs the current key to give a doublet."""
    sc, jj, a, b, st = (
        np.zeros(width),
        np.zeros(width, np.int64),
        np.full(width, -1),
        np.full(width, -1),
        np.zeros(width, np.int64),
    )
    jj[0], st[0] = off, s0
    live, cap = 1, 2 * width
    ns, nj, na, nb, nst = (
        np.zeros(cap),
        np.zeros(cap, np.int64),
        np.zeros(cap, np.int64),
        np.zeros(cap, np.int64),
        np.zeros(cap, np.int64),
    )
    for i in range(len(c)):
        ci, m = c[i], 0
        for t in range(live):
            j, s = jj[t], st[t]
            if form == 0:
                u = (ci - sign * k[j]) % N
                p, nx = (u - g * s) % N, u
            else:
                p = (ci - sign * k[j] - s) % N
                nx = (g * s + p) % N
            ns[m] = sc[t] + (lt[a[t], b[t], p] if a[t] >= 0 else lu[p])
            nj[m], na[m], nb[m], nst[m] = j + 1, b[t], p, nx
            m += 1
            if i and ci != c[i - 1]:
                if form == 0:
                    u = (ci - sign * k[j + 1]) % N
                    q, nx, would = (u - g * s) % N, u, (u + sign * k[j]) % N
                else:
                    q = (ci - sign * k[j + 1] - s) % N
                    nx, would = (g * s + q) % N, (q + s + sign * k[j]) % N
                if would == c[i - 1]:
                    ns[m] = sc[t] + (lt[a[t], b[t], q] if a[t] >= 0 else lu[q])
                    nj[m], na[m], nb[m], nst[m] = j + 2, b[t], q, nx
                    m += 1
        if width == 1:
            o = 0 if m == 1 or ns[0] >= ns[1] else 1
            sc[0], jj[0], a[0], b[0], st[0] = ns[o], nj[o], na[o], nb[o], nst[o]
            continue
        order = np.argsort(-ns[:m])[:width]
        live = len(order)
        for t in range(live):
            o = order[t]
            sc[t], jj[t], a[t], b[t], st[t] = ns[o], nj[o], na[o], nb[o], nst[o]
    return sc[0] / len(c)


@njit(cache=True)
def prefilter(c, k, offsets, states, g, sign, form, lt, lu):
    """Score every offset and starting state by a greedy pass over the first runes."""
    out = np.zeros(offsets * states)
    for off in range(offsets):
        for s0 in range(states):
            out[off * states + s0] = beam(c, k, off, s0, g, sign, form, 1, lt, lu)
    return out


def search(c: np.ndarray, k: np.ndarray, offsets: int, g: int, sign: int, form: int, model: lp.NGram) -> tuple:
    """Search every offset and start state of a stream and form with the prefilter and skip beam."""
    states = 1 if form == 0 else N
    pre = prefilter(c[:PRE], k, offsets, states, g, sign, form, model.lt, model.lu)
    best = (-99.0, "")
    for x in np.argsort(-pre)[:TOP]:
        off, s0 = int(x) // states, int(x) % states
        v = float(beam(c, k, off, s0, g, sign, form, WIDTH, model.lt, model.lu))
        if v > best[0]:
            best = (v, f"gain {g}, offset {off}, state {s0}")
    return best


def encipher(plain: list[int], *, k: np.ndarray, off: int, g: int, form: int, rng: np.random.Generator) -> np.ndarray:
    """Plants at SKIP's rate: a would-be doublet takes the next key term and the state stands."""
    s, j, c = int(rng.integers(0, N)), off, []
    for p in plain:
        ns = (g * s + p) % N
        out = ns if form == 0 else (p + s) % N
        r = (out + int(k[j])) % N
        j += 1
        while c and r == c[-1] and rng.random() < SKIP:
            r = (out + int(k[j])) % N
            j += 1
        c.append(r)
        s = ns
    return np.array(c, dtype=np.int64)


def offsets_of(key: str) -> int:
    """Return the offsets to search for a key: all of them for prime streams, else the primer length."""
    return OFFSETS if key in ("phi(p_n)", "p_n") else len(runes(key))


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    c, cn = np.array(c, dtype=np.int64), np.array(cn, dtype=np.int64)
    rows = []
    for form, name in enumerate(FORMS):
        for key, k in ks.items():
            for g in GAINS:
                for sign in (1, -1):
                    r = search(c, k, offsets_of(key), g, sign, form, d2.MODEL)
                    nl = search(cn, k, offsets_of(key), g, sign, form, d2.MODEL)
                    rows.append((r[0], nl[0], f"{name}, {key}, sign {sign:+d}", i, r[1]))
    return rows


def main() -> None:
    """Run the controls and the rolling-feedback search on the heads and nulls."""
    ks = keys()
    print(f"python {sys.version.split()[0]}; streams {len(ks)}; shortest {min(map(len, ks.values()))}", flush=True)
    if not min(map(len, ks.values())) > OFFSETS + 2 * d2.HEAD + 2:
        raise ValueError("failed check: min(map(len, ks.values())) > OFFSETS + 2 * d2.HEAD + 2")
    rng = np.random.default_rng(438)
    best = -99.0
    for form, name in enumerate(FORMS):
        for key in ("phi(p_n)", "p_n", "DIVINITY"):
            runs = []
            for _ in range(PLANTS):
                s, g = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(2, 29))
                off = int(rng.integers(0, offsets_of(key)))
                plant = encipher(PLAIN[3][s : s + d2.HEAD], k=ks[key], off=off, g=g, form=form, rng=rng)
                runs.append(search(plant, ks[key], offsets_of(key), g, 1, form, HELD)[0])
            best = max(best, *runs)
            print(f"controls {name}, {key}: {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    report(label=f"#438 rolling plaintext feedback ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
