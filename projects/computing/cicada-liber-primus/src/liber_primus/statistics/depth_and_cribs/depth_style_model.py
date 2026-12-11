"""Round #519: #518's depth test under a model matched to the solved pages' style. Held passages are ranked by
in-domain (solved first half) minus general (novel) cross-entropy (Moore and Lewis 2010) and mixed in probability;
weights tuned on plant z over the solved second half and a held Burton slice. Stages: select, tune.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.depth_and_cribs.depth_style_model
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import words
from liber_primus.core import gematria as lp
from liber_primus.keysearch.book_running_keys import sacred_texts_shelves as r076
from liber_primus.keysearch.book_running_keys import untested_books as k2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.depth_and_cribs import two_text_depth as p
from liber_primus.statistics.shared_machinery import page_alignment_battery as b

N = lp.N
PASSAGE = 300
# The first tuning pass (pairs could share text) favoured these; the grid is cut to keep a run under 30 minutes.
SHARES = (0.2, 0.4)
# Mixture weights (selection, solved half, novel); the novel's weight is what remains.
WEIGHTS = ((0.7, 0.1), (0.8, 0.1), (0.9, 0.05))
TUNE_PAIRS, TUNE_LENGTH = 64, 200
BURTON, HOLD = "early/pg10800.txt", 0.2
CORPORA = lp.RAW / "corpora"
EXTRA = ("new_inquisition.txt", "zen_buddhism.txt", "europe_preludium.txt", "europe_prophecy.txt", "shalott.txt")
_solved = p._solved
DEV = _solved[len(_solved) // 2 :]
STORE = b.OUT / "r519_lm.npz"


def pool_texts() -> dict[str, np.ndarray]:
    """Every held text but the solved pages, as one rune stream each."""
    raw = k2._ORIGINAL() | k2.books()
    out = {k: [w for w in k1.words(v) if w] for k, v in raw.items()}
    for f in EXTRA:
        out[f] = [w for w in k1.words((k1.KT / f).read_text(encoding="utf-8")) if w]
    out |= r076.texts()
    for shelf in ("early", "middle"):
        for f in sorted((CORPORA / shelf).glob("pg*.txt")):
            t = f.read_text(encoding="utf-8")
            out[f"{shelf}/{f.name}"] = words(t[t.index("*** START") : t.index("*** END")])
    return {k: np.array([r for w in ws for r in w], dtype=np.int64) for k, ws in out.items() if ws}


def bigram(flat: np.ndarray) -> np.ndarray:
    """Return log P(next | last) as an N^2 array, add-half smoothed: the solved half is too small for longer context."""
    c = np.bincount(flat[:-1] * N + flat[1:], minlength=N * N).reshape(N, N) + 0.5
    return np.log(c / c.sum(axis=1, keepdims=True)).ravel()


def bigram_scores(flat: np.ndarray, *, lm: np.ndarray) -> np.ndarray:
    """Return the bigram model score of each adjacent rune pair of the flat text."""
    return lm[flat[:-1] * N + flat[1:]]


def rune_scores(flat: np.ndarray, *, lm: np.ndarray) -> np.ndarray:
    """Log probability of each rune after its first three, under a four-gram array."""
    ctx = (flat[:-3] * N + flat[1:-2]) * N + flat[2:-1]
    return lm[ctx * N + flat[3:]]


def passages(texts: dict[str, np.ndarray]) -> tuple[list[str], np.ndarray]:
    """Cut each text into fixed-length passages and return their source names and runes."""
    names, cuts = [], []
    for k, v in texts.items():
        for i in range(0, len(v) - PASSAGE + 1, PASSAGE):
            names.append(k)
            cuts.append(v[i : i + PASSAGE])
    return names, np.array(cuts)


def stage_select() -> None:
    """Rank held passages by in-domain minus general cross-entropy and save the ranking."""
    texts = pool_texts()
    names, cuts = passages(texts)
    fit, gen = bigram(p.FIT), bigram(p.TRAIN)
    diff = np.array([bigram_scores(c, lm=gen).mean() - bigram_scores(c, lm=fit).mean() for c in cuts])
    order = np.argsort(diff)
    np.savez(b.OUT / "r519_select.npz", cuts=cuts, diff=diff, names=np.array(names))
    print(f"pool: {len(texts)} texts, {sum(map(len, texts.values()))} runes, {len(cuts)} passages of {PASSAGE}")
    tally: dict[str, int] = {}
    for i in order[: int(0.1 * len(order))]:
        tally[names[i]] = tally.get(names[i], 0) + 1
    print("top tenth by source:", sorted(tally.items(), key=lambda kv: -kv[1])[:15])
    for k in ("solved dev", "novel held"):
        flat = {"solved dev": DEV, "novel held": p.HELD[:20000]}[k]
        print(
            f"{k}: in-domain {bigram_scores(flat, lm=fit).mean():.3f}, general {bigram_scores(flat, lm=gen).mean():.3f}"
        )


def held_burton(names: np.ndarray) -> np.ndarray:
    """Indexes of Burton's last passages, kept out of every model."""
    idx = np.flatnonzero(names == BURTON)
    return idx[int((1 - HOLD) * len(idx)) :]


def mixture(share: float, *, w_sel: float, w_fit: float, cuts: np.ndarray, diff: np.ndarray, back: bool) -> np.ndarray:
    """Mix the selection, solved half and novel in probability and return the log model."""
    keep = cuts[np.argsort(diff)[: max(1, int(share * len(cuts)))]].ravel()
    parts = [(w_sel, keep), (w_fit, p.FIT), (1 - w_sel - w_fit, p.TRAIN)]
    return np.log(sum(w * np.exp(p.language(t[::-1] if back else t)) for w, t in parts if w > 0))


_LM = np.zeros(0)


def _init(lm: np.ndarray) -> None:
    global _LM
    _LM = lm


def _score(task: tuple) -> float:
    a, b_ = task
    return p.pair_score(a, b_=b_, lma=_LM, lmb=_LM, sign=1, keep=p.KEEP, band=p.SHORT, skip=p.SKIP)


def pair_z(lm: np.ndarray, *, text: np.ndarray, ctl: np.ndarray, rng: np.random.Generator) -> float:
    """Mean z of forward Vigenere plant pairs, one text from each half, against unrelated control pairs."""
    tasks, cut = [], len(text) // 2
    for _ in range(TUNE_PAIRS):
        key = rng.integers(N, size=3 * TUNE_LENGTH)
        i, j = int(rng.integers(cut - TUNE_LENGTH)), cut + int(rng.integers(len(text) - cut - TUNE_LENGTH))
        tasks.append(
            (
                p.enciphered(text[i : i + TUNE_LENGTH], key=key, sign=1),
                p.enciphered(text[j : j + TUNE_LENGTH], key=key, sign=1),
            )
        )
    half = len(ctl) // 2
    for _ in range(TUNE_PAIRS):
        i, j = int(rng.integers(half - TUNE_LENGTH)), half + int(rng.integers(len(ctl) - half - TUNE_LENGTH))
        tasks.append((ctl[i : i + TUNE_LENGTH], ctl[j : j + TUNE_LENGTH]))
    with ProcessPoolExecutor(p.JOBS, initializer=_init, initargs=(lm,)) as ex:
        v = np.array(list(ex.map(_score, tasks, chunksize=4)))
    plant, null = v[:TUNE_PAIRS], v[TUNE_PAIRS:]
    return float((plant.mean() - null.mean()) / null.std())


def stage_tune() -> None:
    """Tune the mixture weights on plant z over the solved second half and a held Burton slice."""
    sel = np.load(b.OUT / "r519_select.npz")
    held = held_burton(sel["names"])
    out = np.ones(len(sel["cuts"]), bool)
    out[held] = False
    cuts, diff = sel["cuts"][out], sel["diff"][out]
    burton = sel["cuts"][held].ravel()
    b_dev, b_test = burton[: len(burton) // 2], burton[len(burton) // 2 :]
    _, lay = p.s1.unsolved()
    ctl = p.s1.english_controls(lay)["C1 uniform key, skip"]

    def both(lm: np.ndarray) -> tuple[float, float]:
        return (
            pair_z(lm, text=DEV, ctl=ctl, rng=np.random.default_rng(5190)),
            pair_z(lm, text=b_dev, ctl=ctl, rng=np.random.default_rng(5192)),
        )

    base = both(p.LM)
    print(f"held Burton {len(burton)} runes; #518 model on dev: solved {base[0]:.2f}, Burton {base[1]:.2f}", flush=True)
    best = (sum(base), None)
    for share in SHARES:
        for w_sel, w_fit in WEIGHTS:
            z = both(mixture(share, w_sel=w_sel, w_fit=w_fit, cuts=cuts, diff=diff, back=False))
            print(
                f"share {share} weights sel {w_sel} fit {w_fit}: dev z solved {z[0]:.2f}, Burton {z[1]:.2f}", flush=True
            )
            if sum(z) > best[0]:
                best = (sum(z), (share, w_sel, w_fit))
    if best[1] is None:
        raise SystemExit("no mixture beat #518's model on the dev sets")
    share, w_sel, w_fit = best[1]
    lm, back = (mixture(share, w_sel=w_sel, w_fit=w_fit, cuts=cuts, diff=diff, back=r) for r in (False, True))
    np.savez(STORE, lm=lm, back=back, choice=np.array([share, w_sel, w_fit]), burton=b_test)
    for name, flat in (("solved dev", DEV), ("Burton test", b_test), ("novel", p.HELD[:20000])):
        print(
            f"per rune on {name}: chosen {rune_scores(flat, lm=lm).mean():.3f}, #518 {rune_scores(flat, lm=p.LM).mean():.3f}"
        )
    for name, flat in (("Burton test", b_test), ("novel", p.HELD[:40000])):
        new, old = (pair_z(m, text=flat, ctl=ctl, rng=np.random.default_rng(5193)) for m in (lm, p.LM))
        print(f"chosen {best[1]} on {name}: pair z {new:.2f}; #518 model {old:.2f}", flush=True)


def main() -> None:
    """Run the STAGE env stage: select or tune."""
    {"select": stage_select, "tune": stage_tune}[os.environ["STAGE"]]()


if __name__ == "__main__":
    main()
