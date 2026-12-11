"""Round #210: keys laid from each segment's end (the reversed segment under a reversed-plaintext model) or over
boustrophedon lines (odd or even lines of the iddqd master reversed). Running keys through #008.2's stream search
and repeating keys through #008.5's cyclic search, skip rule, on 200-rune heads beside permuted copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.key_family_tests.key_laid_from_segment_end
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

HEAD, HIT = 200, k1.HIT
FORMS = ("from the end", "boustrophedon, odd lines reversed", "boustrophedon, even lines reversed")


@cache
def model(form: str) -> lp.NGram:
    """Return the trigram model, reversed for keys laid from the segment end."""
    plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    return lp.NGram([s[::-1] for s in plain] if form == "from the end" else plain)


def lines(i: int) -> list[list[int]]:
    """Return segment i's lines from the iddqd master's '/' and '%' marks."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    seg = text[text.index("\n\n", text.index("Page")) :].split("$")[i]
    out = [[lp.IDX[c] for c in ln if c in lp.IDX] for ln in seg.replace("%", "/").split("/")]
    return [ln for ln in out if ln]


def heads(rng: np.random.Generator) -> dict[str, list[tuple[int, list[int], list[int]]]]:
    """Return the heads and permuted copies per form, cut from the segment ends or boustrophedon lines."""
    out = {f: [] for f in FORMS}
    for i in lp.UNSOLVED:
        ls = lines(i=i)
        flat = [r for ln in ls for r in ln]
        if len(flat) < HEAD:
            continue
        forms = {
            FORMS[0]: flat[::-1],
            FORMS[1]: [r for j, ln in enumerate(ls) for r in (ln[::-1] if j % 2 else ln)],
            FORMS[2]: [r for j, ln in enumerate(ls) for r in (ln if j % 2 else ln[::-1])],
        }
        for f, c in forms.items():
            out[f].append((i, c[:HEAD], list(dshuffle(np.array(c[:HEAD]), rng=rng))))
    return out


def keys() -> tuple[dict[str, np.ndarray], dict[str, list[int]]]:
    """Return the running and repeating key sets."""
    plain = np.array([r for ws in lp.plain_segments() for w in ws for r in w], dtype=np.int64)
    run = r95.streams() | {"solved text, indices": plain} | k1.text_streams()
    rep = k1.number_lists() | {w: runes(w) for w in k1.PRIMERS}
    return run, rep


def _work(item: tuple[str, str, str, list[int] | np.ndarray, list]) -> list[tuple]:
    form, kind, name, k, hs = item
    m = model(form=form)
    rows = []
    for i, c, cn in hs:
        if kind == "running":
            real, desc = e4.search(c=c, k=np.asarray(k), model=m)
            null, _ = e4.search(c=cn, k=np.asarray(k), model=m)
        else:
            real, desc = k1.cyclic_search(c=c, k=list(k), model=m)
            null, _ = k1.cyclic_search(c=cn, k=list(k), model=m)
        rows.append((real, null, f"{kind} {name}", i, desc))
    return rows


def controls() -> dict[str, float]:
    """Return the scores of the planted reversed controls."""
    plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    p = plain[3][-HEAD:][::-1]
    k2 = k1.text_streams()["Blake, Book of Urizen :: phi(prime)"]
    k5 = k1.number_lists()["KNOW THIS squares summed"]
    m = lp.NGram([s[::-1] for n, s in enumerate(plain) if n != 3])
    mf = lp.NGram([s for n, s in enumerate(plain) if n != 3])
    return {
        "from the end, running": e4.search(c=k1.encipher(plain=p, k=k2, off=4000), k=k2, model=m)[0],
        "from the end, repeating": k1.cyclic_search(c=k1.encipher(plain=p, k=np.array(k5), off=7), k=k5, model=m)[0],
        "boustrophedon, running": e4.search(c=k1.encipher(plain=plain[3][:HEAD], k=k2, off=4000), k=k2, model=mf)[0],
    }


def main() -> None:
    """Run the controls, then each key form on the heads and permuted copies, optionally by part."""
    rng = np.random.default_rng(210)
    hs = heads(rng=rng)
    run, rep = keys()
    # R210_PART i/n slices both key lists by sorted name, for timing and for parts under 30 minutes
    i, n = map(int, os.environ.get("R210_PART", "0/1").split("/"))
    run, rep = ({k: d[k] for k in sorted(d)[i::n]} for d in (run, rep))
    print(
        f"python {sys.version.split()[0]}; forms {len(FORMS)}; segments {[i for i, _, _ in hs[FORMS[0]]]}; "
        f"running keys {len(run)}; repeating keys {len(rep)}; hit at {HIT}",
        flush=True,
    )
    ctrl = controls()
    print(f"controls: {ctrl}", flush=True)
    jobs = [(f, "running", n, k, hs[f]) for f in FORMS for n, k in run.items()]
    jobs += [(f, "repeating", n, k, hs[f]) for f in FORMS for n, k in rep.items()]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(_work, jobs, chunksize=4))
    low = min(ctrl.values())
    for f in FORMS:
        fr = [r for job, rs in zip(jobs, rows, strict=True) if job[0] == f for r in rs]
        k1.report(label=f"#210 {f}, skip rule ({len(fr)} searches)", rows=fr, ctrl=low)


if __name__ == "__main__":
    main()
