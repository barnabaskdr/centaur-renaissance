"""Roadmap #162: where #155's tied layer search loses a planted control. For each of the 16 layer controls: the planted
offset, the F runes per window, the true offset's rank and picked phase in each window's merged scores, and the
rescorer's score at the true offset under the true phase.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.layer_diagnostics.layer_control_misses
"""

import sys

import numpy as np

from liber_primus.bounds.other_ciphers import primitive_compositions as e1
from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.layer_search import tied_phase_layer as r154
from liber_primus.keysearch.per_word_shift import text_streams_interrupters as r99
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100
from liber_primus.keysearch.planted_controls import red_team_blind_test as r139
from liber_primus.keysearch.planted_controls import red_team_sign_layer as r150
from liber_primus.keysearch.shared_engines import gpu_word_scorer as gs
from liber_primus.keysearch.shared_engines import skip_aware_scorer as sk
from liber_primus.keysearch.shared_engines import whole_segment_search as ws


def _planted(item: tuple) -> int:
    _, _, seg, text, transform, where = item[:6]
    held, _ = r139._streams(text=text, transform=transform)
    room = 3 * len(r100.whole(words=ws.plaintexts(model=r139.MODEL)[seg])[0])
    return room + int(where * (len(held) - 2 * room))


def _rank(g: np.ndarray, at: int) -> tuple[int, int]:
    j = at + int(np.argmax(g[at : at + sk.SLACK + 1]))
    return int((g > g[j]).sum()), j


def main() -> None:
    """Print, per layer control, the planted offset, F runes, true offset rank and rescored phase."""
    items: list[tuple] = [(*i[:8], 0) for i in r150.plan(seed=150) if i[1] in r150.MECHANISMS[4:]]
    print(f"python {sys.version.split()[0]}; controls {len(items)}; kept per form {sk.CANDIDATES}", flush=True)
    ws.use(model=r139.MODEL)
    a, b = slice(0, r99.PRE), slice(r99.PRE, 2 * r99.PRE)
    for item in items:
        c, widx, held = r150.plant(item)
        k, layer, form = held.astype(np.int64), item[1], item[6]
        off = _planted(item)
        cs = r154.copies(k=k, layer=layer)
        ks = [gs.key(k=x) for x in cs]
        n, true = len(k) - len(c), (-off) % len(layer)
        shift = r99.PRE - int((c[a] == lp.F).sum())
        fa, fb = int((c[a] == lp.F).sum()), int((c[b] == lp.F).sum())
        line = [f"   {layer:13s} control {item[0]:2d} form {form:9s} offset {off} true phase {true}; F {fa}/{fb}"]
        for name, win, sh, back in (("A", a, 0, 0), ("B", b, shift, sk.SLACK)):
            row = []
            for f in r91.FORMS:
                g, phase = r154._merged(c=c[win], widx=widx[win], ks=ks, form=f, n=n, excl=item[2], shift=sh, back=back)
                rank, j = _rank(g=g, at=off)
                row.append(f"{f}: rank {rank} at +{j - off} phase {phase[j]}")
            line.append(f"      window {name}: " + "; ".join(row))
        sc = sk.programme_at(
            c=c, widx=widx, k=cs[true], form=form, offs=np.array([off]), excl=item[2], slack=sk.SLACK, skips=True
        )
        best = r154.search_tied(
            family="text", c=c, widx=widx, k=k, excl=item[2], forms=tuple(r91.FORMS), scale=1, windows=2, back=sk.SLACK
        )
        line.append(f"      rescorer at the true offset and phase {sc[0]:.3f}; tied search {best[0]:.3f} ({best[1]})")
        print("\n".join(line), flush=True)
    print(f"line {r139.LINE}; e1 layer DIVINITY {list(e1.key_array(name='DIVINITY', n=8))}")


if __name__ == "__main__":
    main()
