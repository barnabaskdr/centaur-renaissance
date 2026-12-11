"""Roadmap #129: 40 controls under #119's search, each enciphered plainly and with a key that skips one value on 81% of
would-be doublets, scored by the unchanged whole-segment search against #119's highest line.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.planted_controls.skip_control_power
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.per_word_shift import text_streams_interrupters as r99
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

RUN = ws.Run(model="pooled", texts="held", forms=tuple(r91.FORMS), negate=False, label="skip power", gpu=True)
LINE, CONTROLS, PASS, Q = -4.988, 40, 36, 0.81


def trace(item: tuple, *, skip: bool) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return a control's ciphertext, word index and the runes where its key skipped, with the skip rule when set."""
    s, family, seg, kname, off, form, woff, wname, texts = item
    rng = np.random.default_rng(1290 + s)
    k, named = np.asarray(ws.streams(family=family, texts=texts)[kname], dtype=np.int64), r95.streams()
    p, widx = r100.whole(words=ws.plaintexts(model=RUN.model)[seg])
    sign, kk = r91.FORMS[form]
    c, j, skips = [], off, []
    for t, r in enumerate(p):
        if r == lp.F:
            c.append(lp.F)
            continue
        x = int(sign * (r + kk * k[j] + named[wname][widx[t] + woff]) % lp.N)
        while skip and c and x == c[-1] and rng.random() < Q:
            j += 1
            skips.append(t)
            x = int(sign * (r + kk * k[j] + named[wname][widx[t] + woff]) % lp.N)
        c.append(x)
        j += 1
    return np.array(c), widx, skips


def encipher(item: tuple, *, skip: bool) -> tuple[np.ndarray, np.ndarray, int]:
    """Return a control's ciphertext, word index and doublet count, with the skip rule when skip is set."""
    c, widx, _ = trace(item=item, skip=skip)
    return c, widx, int((c[1:] == c[:-1]).sum())


def _score(job: tuple[tuple, bool]) -> tuple[float, str, int, int]:
    item, skip = job
    ws.use(model=RUN.model)
    c, widx, dbl = encipher(item=item, skip=skip)
    k = np.asarray(ws.streams(family=item[1], texts=RUN.texts)[item[3]], dtype=np.int64)
    sc, desc = ws.search_gpu(family=item[1], c=c, widx=widx, k=k, excl=item[2], forms=RUN.forms, scale=1)
    return sc, desc, dbl, len(c)


def plan(seed: int, count: int, texts: str = RUN.texts) -> list[tuple]:
    """Return count controls drawn under seed, their text keys from the texts family."""
    rng = np.random.default_rng(seed)
    named = r95.streams()
    plan, wnames = [], list(named)
    for s in range(count):
        family = ("named", "text")[s % 2]
        ks = ws.streams(family=family, texts=texts)
        seg = int(rng.choice(r100.CONTROL_SEGMENTS))
        n = sum(map(len, lp.plain_segments()[seg]))
        # room for the skips: about one extra key value per 36 runes
        fit = [name for name in ks if len(ks[name]) > 2 * n + r99.TOP]
        kname = fit[rng.integers(len(fit))]
        top = min(r95.OFFSETS, len(ks[kname]) - 2 * n) if family == "named" else len(ks[kname]) - 2 * n
        off = int(rng.integers(top))
        form = RUN.forms[rng.integers(len(RUN.forms))]
        plan.append(
            (s, family, seg, kname, off, form, int(rng.integers(1_000)), wnames[rng.integers(len(wnames))], texts)
        )
    return plan


def main() -> None:
    """Score plain and skipping controls with the whole-segment search and report hits."""
    items = plan(seed=129, count=CONTROLS)
    print(f"python {sys.version.split()[0]}; controls {CONTROLS}; skip probability {Q}", flush=True)
    jobs = [(item, skip) for skip in (False, True) for item in items]
    with ProcessPoolExecutor(max_workers=ws.WORKERS_GPU) as pool:
        res = dict(zip(jobs, pool.map(_score, jobs), strict=True))
    for skip in (False, True):
        passed = exact = dbl = runes = 0
        for item in items:
            sc, desc, d, n = res[(item, skip)]
            hit = desc.endswith(f"{item[5]} offset {item[4]}")
            passed, exact, dbl, runes = passed + (sc > LINE), exact + hit, dbl + d, runes + n - 1
            print(
                f"   {'skip' if skip else 'plain'} control {item[0]}: segment {item[2]}, {item[1]} {item[3]} {item[5]} "
                f"offset {item[4]} → {sc:.3f} ({desc}); exact {hit}; doublets {d}"
            )
        print(
            f"{'skip' if skip else 'plain'}: {passed} of {CONTROLS} above #119's highest line {LINE}; exact {exact}; "
            f"doublet share {dbl / runes:.4f}",
            flush=True,
        )
    passed = sum(res[(item, True)][0] > LINE for item in items)
    print(f"skip power: {passed} of {CONTROLS}; search covers skipping keys: {passed >= PASS}")


if __name__ == "__main__":
    main()
