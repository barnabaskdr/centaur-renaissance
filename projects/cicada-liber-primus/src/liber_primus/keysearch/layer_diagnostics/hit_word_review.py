"""Round #175's review pass: decode a hit word by word with skipscore's programme, keeping each word's best path and
per-word shift instead of summing them, beside the same search and decoder on two difference-permuted copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.layer_diagnostics.hit_word_review
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.layer_search import tied_phase_layer as r154
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100
from liber_primus.keysearch.shared_engines import compiled_prefilter as r114
from liber_primus.keysearch.shared_engines import gpu_word_scorer as gs
from liber_primus.keysearch.shared_engines import skip_aware_scorer as sk
from liber_primus.keysearch.shared_engines import whole_segment_search as ws
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

SEG, NAME, LAYER, COPY, FORM, OFF = (
    7,
    "Britannica 1911, Chitral to Cincinnati :: word GP sum",
    "FIRFUMFERENFE",
    4,
    "c = p + k",
    18851,
)


def _logp(x: list[int], *, lu: np.ndarray, lb: np.ndarray, lt: np.ndarray) -> float:
    pr = np.log2(lu[x[0]])
    if len(x) > 1:
        pr += np.log2(lb[x[0] * 29 + x[1]])
    for i in range(2, len(x)):
        pr += np.log2(lt[(x[i - 2] * 29 + x[i - 1]) * 29 + x[i]])
    return float(pr)


def _word(c, *, st, n, k, o, d0, sign, ks, model):
    _, _, lu, lb, lt = model
    out = []

    def walk(i, d, kv, inter):
        if i == n:
            rel, acc, prev = [], 0, -1
            for j in range(n):
                if inter[j]:
                    rel.append(-1)
                    continue
                if prev >= 0:
                    acc += sign * ((c[st + j] - c[st + prev]) % 29) - ks * (kv[j] - kv[prev])
                rel.append(acc % 29)
                prev = j
            best = max(
                ([0 if r < 0 else (f + r) % 29 for r in rel] for f in range(29)),
                key=lambda x: _logp(x, lu=lu, lb=lb, lt=lt),
            )
            out.append((d, _logp(best, lu=lu, lb=lb, lt=lt), best))
            return
        t, idx = st + i, o + st + i + d
        if 0 <= idx < len(k):
            walk(i + 1, d, [*kv, int(k[idx])], [*inter, 0])
        if c[t] == lp.F:
            walk(i + 1, d - 1, [*kv, 0], [*inter, 1])
        if t > 0 and idx >= 0 and idx + 1 < len(k) and (c[t] - c[t - 1] - sign * ks * (k[idx + 1] - k[idx])) % 29 == 0:
            walk(i + 1, d + 1, [*kv, int(k[idx + 1])], [*inter, 0])

    walk(0, d0, [], [])
    return out


def decode(c: np.ndarray, *, widx: np.ndarray, k: np.ndarray, form: str, o: int) -> tuple[float, str]:
    """Return the Viterbi path's per-rune score and its words."""
    sign, ks = r91.FORMS[form]
    model = r114._model(excl=-1)
    starts = np.flatnonzero(np.diff(widx, prepend=-1))
    lens = np.diff(np.append(starts, len(widx)))
    states = {d: (0.0, []) for d in range(-sk.SLACK, 1)}
    for st, n in zip(starts, lens, strict=True):
        new = {}
        for d0, (sc, words) in states.items():
            if o + st + d0 < 0:
                continue
            for d, v, x in _word(c=c, st=st, n=n, k=k, o=o, d0=d0, sign=sign, ks=ks, model=model):
                if d not in new or sc + v > new[d][0]:
                    new[d] = (sc + v, [*words, lp.latin(x)])
        top = max(v[0] for v in new.values())
        states = {d: v for d, v in new.items() if v[0] >= top - sk.BEAM}
    sc, words = max(states.values(), key=lambda v: v[0])
    return sc / (len(c) - len(starts)), " ".join(words)


def best_offset(c: np.ndarray, *, widx: np.ndarray, k: np.ndarray, form: str) -> tuple[float, int]:
    """Return the search's best skip-aware score on this copy of the key, from the GPU's top 64 offsets."""
    n = len(k) - len(c)
    g = gs.scores(c=c[:120], widx=widx[:120], k=gs.key(k=k), form=form, offs=np.arange(n), excl=-1)
    top = sk._top(g=g, m=sk.CANDIDATES)
    sc = sk.programme_at(c=c, widx=widx, k=k, form=form, offs=top, excl=-1, slack=sk.SLACK, skips=True)
    return float(sc.max()), int(top[int(np.argmax(sc))])


def main() -> None:
    """Decode the hit word by word and print its per-word paths beside the permuted copies."""
    ws.use(model="pooled")
    k = r154.copies(k=np.asarray(r154.forward()[NAME], dtype=np.int64), layer=LAYER)[COPY]
    c, widx = r100.whole(words=lp.segments()[SEG][0])
    print(f"python {sys.version.split()[0]}; segment {SEG} ({len(c)} runes); {NAME} + {LAYER} copy {COPY}, {FORM}")
    rescored = sk.programme_at(
        c=c, widx=widx, k=k, form=FORM, offs=np.array([OFF]), excl=-1, slack=sk.SLACK, skips=True
    )
    sc, text = decode(c=c, widx=widx, k=k, form=FORM, o=OFF)
    print(f"hit offset {OFF}: search score {float(rescored[0]):.3f}, best path {sc:.3f}\n  {text}\n")
    rng = np.random.default_rng(175)
    for j in range(2):
        cp = np.array(dshuffle(c=c, rng=rng), dtype=np.int64)
        s, o = best_offset(c=cp, widx=widx, k=k, form=FORM)
        sc, text = decode(c=cp, widx=widx, k=k, form=FORM, o=o)
        print(f"permuted copy {j}, its best offset {o}: search score {s:.3f}, best path {sc:.3f}\n  {text}\n")


if __name__ == "__main__":
    main()
