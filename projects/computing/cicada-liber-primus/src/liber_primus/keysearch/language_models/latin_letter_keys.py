"""Round #263: keys of single Latin letters (#008.5's primers cycled, the translation as running key) consumed per
Latin letter of the plaintext rune, so digraph runes take two key letters, under the skip rule; a 30-rune greedy
prefilter and a width-4 beam on the eight heads beside permuted copies, with two planted controls.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.language_models.latin_letter_keys
"""

import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import BEAM

PRE, TOP, RATE = 30, 8, 0.81
LAT = [len(x) for x in lp.LATIN]
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def letters(text: str) -> list[int]:
    """Return the rune index of each Latin letter of a text."""
    return [runes(ch)[0] for ch in re.sub(r"[^A-Z]", "", text.upper())]


def keys() -> dict[str, tuple[list[int], bool]]:
    """Return the primer and translation letter keys, flagged cyclic or running."""
    out = {f"primer {w}": (letters(w), True) for w in k1.PRIMERS}
    body = re.sub(r"[\d.]+", " ", lp.TRANSLATION.read_text(encoding="utf-8"))
    out["translation, running"] = (letters(body), False)
    return out


def encipher(plain: list[int], *, k: list[int], off: int, rng: np.random.Generator) -> list[int]:
    """Encipher consuming one key letter per Latin letter of each rune, doublets at the observed rate."""
    out, j = [], off
    for p in plain:
        c = (p + k[j % len(k)]) % lp.N
        if out and c == out[-1] and rng.random() < RATE:
            j += 1
            c = (p + k[j % len(k)]) % lp.N
        out.append(c)
        j += LAT[p]
    return out


def prefilter(c: list[int], k: list[int], off: int, sign: int, model: lp.NGram) -> float:
    """Return the greedy score of the first runes at one offset and sign."""
    j, p, sc = off, [], 0.0
    for ci in c[:PRE]:
        r = (ci - sign * k[j % len(k)]) % lp.N
        sc += float(model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r])
        p.append(r)
        j += LAT[r]
    return sc


def decrypt(c: list[int], *, k: list[int], off: int, sign: int, model: lp.NGram) -> tuple[float, tuple[int, ...]]:
    """Decrypt by beam consuming one key letter per Latin letter."""
    beams = [(0.0, off, ())]
    for i, ci in enumerate(c):
        nxt = []
        for sc, j, p in beams:
            r = (ci - sign * k[j % len(k)]) % lp.N
            opts = [(r, j + LAT[r])]
            if i and ci != c[i - 1]:
                q = (ci - sign * k[(j + 1) % len(k)]) % lp.N
                if (q + sign * k[j % len(k)]) % lp.N == c[i - 1]:
                    opts.append((q, j + 1 + LAT[q]))
            for r2, j2 in opts:
                inc = model.lt[p[-2], p[-1], r2] if len(p) >= 2 else model.lu[r2]
                nxt.append((sc + float(inc), j2, (*p, r2)))
        beams = sorted(nxt, key=lambda b: -b[0])[:BEAM]
    return beams[0][0] / len(c), beams[0][2]


def search(c: list[int], k: list[int], cyclic: bool, model: lp.NGram) -> tuple[float, str]:
    """Return the best score and decrypt over offsets, prefiltered then beamed."""
    offs = range(len(k)) if cyclic else range(len(k) - 3 * len(c))
    best = (-99.0, "")
    for sign in (1, -1):
        pre = np.array([prefilter(c=c, k=k, off=o, sign=sign, model=model) for o in offs])
        for o in np.argsort(-pre)[:TOP]:
            sc, p = decrypt(c=c, k=k, off=int(offs[o]), sign=sign, model=model)
            if sc > best[0]:
                best = (sc, f"sign {sign:+d} offset {int(offs[o])} :: {lp.latin(p[:30])}")
    return best


def _work(item: tuple[str, list[int], bool, int, list[int], list[int]]) -> tuple:
    name, k, cyclic, i, c, cn = item
    real, desc = search(c=c, k=k, cyclic=cyclic, model=d2.MODEL)
    null, _ = search(c=cn, k=k, cyclic=cyclic, model=d2.MODEL)
    return real, null, name, i, desc


def main() -> None:
    """Run the planted controls, then every letter key on the heads and permuted copies."""
    rng = np.random.default_rng(263)
    ks = keys()
    print(f"python {sys.version.split()[0]}; keys {len(ks)}; translation letters {len(ks['translation, running'][0])}")
    ctrls = []
    for name, off in (("primer DIVINITY", 3), ("translation, running", 500)):
        k, cyclic = ks[name]
        c = encipher(plain=PLAIN[3][: d2.HEAD], k=k, off=off, rng=rng)
        ctrls.append(search(c=c, k=k, cyclic=cyclic, model=HELD)[0])
        print(f"   control {name} at {off}: {ctrls[-1]:.3f}", flush=True)
    jobs = [(name, k, cyc, i, c, cn) for name, (k, cyc) in ks.items() for i, c, cn in d2.CIPHERS]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_work, jobs))
    k1.report(
        label=f"#263 keys consumed per Latin letter, skip rule ({len(jobs)} searches)",
        rows=rows,
        ctrl=min(ctrls) if all(x >= k1.HIT for x in ctrls) else -99.0,
    )


if __name__ == "__main__":
    main()
