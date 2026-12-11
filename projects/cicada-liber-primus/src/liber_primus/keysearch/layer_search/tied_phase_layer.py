"""Roadmap #154: the CIRCUMFERENCE and DIVINITY layer with its phase tied to the segment start, as the solved pages'
keys start with their section: offset o has one phase, (-o) mod L, so a layer costs the rescorer one list. Skips in
the first window shift the second's phase, so it tries starts up to `back` runes before each offset (#155), each
pass keeping its own top quarter-list (#162).
"""

import os

import numpy as np

from liber_primus.bounds.other_ciphers import primitive_compositions as e1
from liber_primus.core import gematria as lp
from liber_primus.keysearch.book_codes_and_word_keys import tiered_book_codes as r77
from liber_primus.keysearch.layer_search import circumference_divinity_layer as r152
from liber_primus.keysearch.per_word_shift import text_streams_interrupters as r99
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95
from liber_primus.keysearch.shared_engines import gpu_word_scorer as gs
from liber_primus.keysearch.shared_engines import skip_aware_scorer as sk

LAYERS = ("FIRFUMFERENFE", "DIVINITY")
# each window-B start pass keeps this share of a window's list
PER = 4


def forward() -> dict:
    """Return #152's forward streams but φ(prime); FORWARD_PART tier1 or rest keeps a tier, i/n every n-th from i."""
    part, tier1 = os.environ.get("FORWARD_PART", ""), set(r77.tiers()[0])
    # φ(prime) is prime less one, a constant the in-word key differences cancel: #164 scored both identically
    out = {n: k for n, k in r152.bases().items() if not n.endswith(" :: phi(prime)")}
    if "/" in part:
        i, n = map(int, part.split("/"))
        out = {name: out[name] for name in sorted(out)[i::n]}
    elif part:
        out = {n: k for n, k in out.items() if (n.rsplit(" :: ", 1)[0] in tier1) == (part == "tier1")}
    return out


def copies(k: np.ndarray, layer: str) -> list[np.ndarray]:
    """Return the stream with the layer added at each phase; offset o reads copy (-o) mod L."""
    lay = e1.key_array(name=layer, n=len(layer))
    return [(k + lay[(ph + np.arange(len(k))) % len(lay)]).astype(np.int64) for ph in range(len(lay))]


def _merged(
    c: np.ndarray, *, widx: np.ndarray, ks: list, form: str, n: int, excl: int, shift: int, back: int
) -> tuple[np.ndarray, np.ndarray]:
    g, phase = np.full(n, -np.inf, dtype=np.float32), np.zeros(n, dtype=np.int64)
    for d in range(back + 1):
        for ph, kx in enumerate(ks):
            offs = np.arange((d - ph) % len(ks), n, len(ks))
            sc = gs.scores(c=c, widx=widx, k=kx, form=form, offs=offs + shift, excl=excl)
            up = sc > g[offs]
            g[offs[up]], phase[offs[up]] = sc[up], ph
    return g, phase


def _per_pass(
    c: np.ndarray, *, widx: np.ndarray, ks: list, form: str, n: int, excl: int, shift: int, back: int, m: int
) -> np.ndarray:
    out = []
    for d in range(back + 1):
        g = np.full(n, -np.inf, dtype=np.float32)
        for ph, kx in enumerate(ks):
            offs = np.arange((d - ph) % len(ks), n, len(ks))
            g[offs] = gs.scores(c=c, widx=widx, k=kx, form=form, offs=offs + shift, excl=excl)
        top = sk._top(g=g, m=m)
        out.append(np.stack([top, (d - top) % len(ks)]))
    return np.concatenate(out, axis=1)


def _free(c: np.ndarray, *, widx: np.ndarray, ks: list, form: str, n: int, excl: int, shift: int, m: int) -> np.ndarray:
    out = []
    for q, kx in enumerate(ks):
        top = sk._top(g=gs.scores(c=c, widx=widx, k=kx, form=form, offs=np.arange(n) + shift, excl=excl), m=m)
        out.append(np.stack([top, np.full(len(top), q)]))
    return np.concatenate(out, axis=1)


def search_tied(
    family: str,
    c: np.ndarray,
    widx: np.ndarray,
    k: np.ndarray,
    excl: int,
    forms: tuple[str, ...],
    scale: int,
    windows: int,
    back: int = 0,
    anywhere: bool = False,
) -> tuple[float, str]:
    """Return skipscore.search_skip's best over both tied layers, a named stream's offsets capped as there (#171)."""
    n = min(r95.OFFSETS, len(k) - len(c)) if family == "named" else len(k) - len(c)
    best, m = [-99.0, ""], sk.CANDIDATES * scale
    a, b = slice(0, r99.PRE), slice(r99.PRE, 2 * r99.PRE)
    shift = r99.PRE - int((c[a] == lp.F).sum())
    for layer in LAYERS:
        cs = copies(k=k, layer=layer)
        ks = [gs.key(k=x) for x in cs]
        for form in forms:
            if anywhere:
                # #175: every copy at every offset; copies are indexed by key position, so skips need no start passes
                wins = [(c[a], widx[a], 0)] + ([(c[b], widx[b], shift)] if windows == 2 else [])
                wins += [(c, widx, 0)] if family == "named" else []
                pairs = [
                    _free(c=x, widx=w, ks=ks, form=form, n=n, excl=excl, shift=sh, m=m // PER) for x, w, sh in wins
                ]
                _rescore(c=c, widx=widx, cs=cs, form=form, excl=excl, pairs=pairs, layer=layer, best=best)
                continue
            # no skip precedes rune 0, so the first window keeps the tied phase; #154's misses came from the second's
            g, phase = _merged(c=c[a], widx=widx[a], ks=ks, form=form, n=n, excl=excl, shift=0, back=0)
            top = sk._top(g=g, m=m)
            pairs = [np.stack([top, phase[top]])]
            if family == "named":
                # search_skip's named branch also ranks offsets by the whole segment's plain score
                g, phase = _merged(c=c, widx=widx, ks=ks, form=form, n=n, excl=excl, shift=0, back=0)
                top = sk._top(g=g, m=m)
                pairs.append(np.stack([top, phase[top]]))
            if windows == 2:
                pairs.append(
                    _per_pass(
                        c=c[b], widx=widx[b], ks=ks, form=form, n=n, excl=excl, shift=shift, back=back, m=m // PER
                    )
                )
            _rescore(c=c, widx=widx, cs=cs, form=form, excl=excl, pairs=pairs, layer=layer, best=best)
    return float(best[0]), str(best[1])


def _rescore(
    c: np.ndarray, *, widx: np.ndarray, cs: list, form: str, excl: int, pairs: list, layer: str, best: list
) -> None:
    cand = np.unique(np.concatenate(pairs, axis=1), axis=1)
    for ph in range(len(cs)):
        o = cand[0][cand[1] == ph]
        if not len(o):
            continue
        sc = sk.programme_at(c=c, widx=widx, k=cs[ph], form=form, offs=o, excl=excl, slack=sk.SLACK, skips=True)
        j = int(np.argmax(sc))
        if sc[j] > best[0]:
            best[:] = [float(sc[j]), f"{layer} copy {ph} {form} offset {int(o[j])}"]
