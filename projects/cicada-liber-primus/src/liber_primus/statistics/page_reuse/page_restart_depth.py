"""Round #517 part B: one key restarting on each page of a short section, pages reversed or not, skips drifting. Each
page aligns to a key profile from the others, choosing its form. Null: #513's within-page shuffle. Stages: controls,
plants, real; real needs docs/rounds/517.md committed and clean.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.page_reuse.page_restart_depth
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import english
from liber_primus.core import gematria as lp
from liber_primus.statistics.grid_and_geometry.equal_runes_by_place import skipped
from liber_primus.statistics.page_reuse import key_sheet_reuse as reuse
from liber_primus.statistics.shared_machinery import first_departure_battery as s1
from liber_primus.statistics.shared_machinery import page_alignment_battery as b

N, BAND, JOBS, SWEEPS = lp.N, 25, 11, 4
# Callers such as r517_follow reset these two per run.
REPS: int = 2000
RESTARTS: int = 8
SKIP = np.log(1 / 30)
ALPHA, GROUPS, PLANTS = 0.005, 2, 10
SCOPES = {
    "17-19": (17, 19),
    "20-24": (20, 24),
    "25-31": (25, 31),
    "mobius": (32, 39),
    "41-43": (41, 43),
    "44-49": (44, 49),
    "50-56": (50, 56),
    "57-72": (57, 72),
}
FORMS = ("forward", "rows", "lines", "half turn")
_F = np.bincount(np.concatenate([np.array(w) for w in english()]), minlength=N).astype(float) + 1
_F /= _F.sum()
F = np.array([[_F[(c - k) % N] for k in range(N)] for c in range(N)])
LF = np.log(F)


def orders(lay: s1.Layout) -> dict[int, np.ndarray]:
    """Return each page's rune indices as a forms-by-runes array, one reading order per form."""
    line, _, _, _ = reuse.grid(lay)
    out = {}
    for g in np.unique(lay.page):
        idx = np.flatnonzero(lay.page == g)
        rows = [idx[line[idx] == k] for k in np.unique(line[idx])]
        out[int(g)] = np.array([idx, np.concatenate([r[::-1] for r in rows]), np.concatenate(rows[::-1]), idx[::-1]])
    return out


def scope_pages(lay: s1.Layout) -> dict[str, list[int]]:
    """Return the page numbers of each scope section."""
    image, out = lay.page + 2, {}
    for name, (lo, hi) in SCOPES.items():
        keep = lay.seg == 11 if name == "mobius" else (image >= lo) & (image <= hi)
        out[name] = [int(g) for g in np.unique(lay.page[keep])]
    return out


def profile(counts: np.ndarray) -> np.ndarray:
    """Return log P(rune | key column) by column, with the key posterior from the other pages' counts."""
    w = counts @ LF
    w = np.exp(w - w.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    return np.log(w @ F.T * N)


def align(score: np.ndarray, *, runes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Viterbi per form over offsets that only grow, a skip spending key; return best score and each form's columns."""
    forms, length = runes.shape
    h = np.full((forms, BAND), -1e9)
    h[:, 0] = 0.0
    back = np.zeros((length, forms, BAND), bool)
    at = np.arange(forms)[:, None]
    off = np.arange(BAND)
    for i in range(length):
        moved = np.concatenate([np.full((forms, 1), -1e9), h[:, :-1]], axis=1) + SKIP
        back[i] = moved > h
        h = np.maximum(h, moved) + score[i + off, runes[at[:, 0], i, None]]
    end = h.argmax(axis=1)
    cols = np.zeros((forms, length), int)
    for f in range(forms):
        o = int(end[f])
        for i in range(length - 1, -1, -1):
            cols[f, i] = i + o
            o -= int(back[i, f, o])
    return h.max(axis=1), cols


def fit(c: np.ndarray, pages: list[int], order: dict[int, np.ndarray]) -> float:
    """Best gain over restarts from fixed page orders, since a run either locks onto the key or stays lost."""
    orderings = [np.random.default_rng(r).permutation(pages).tolist() for r in range(RESTARTS)]
    return max(once(c, p, order) for p in orderings)


def once(c: np.ndarray, pages: list[int], order: dict[int, np.ndarray]) -> float:
    """Add pages one by one, then sweep each against the rest; return mean log gain per rune at the last sweep."""
    length = max(order[g].shape[1] for g in pages) + BAND + 1
    runes = {g: c[order[g]] for g in pages}
    form = dict.fromkeys(pages, 0)
    cols = {g: np.arange(order[g].shape[1]) for g in pages}
    counts = np.zeros((length, N))
    np.add.at(counts, (cols[pages[0]], runes[pages[0]][0]), 1)
    total = 0.0
    for g in pages[1:]:
        best, path = align(profile(counts), runes=runes[g])
        form[g], cols[g] = int(best.argmax()), path[int(best.argmax())]
        np.add.at(counts, (cols[g], runes[g][form[g]]), 1)
    for _ in range(SWEEPS):
        total = 0.0
        for g in pages:
            np.add.at(counts, (cols[g], runes[g][form[g]]), -1)
            best, path = align(profile(counts), runes=runes[g])
            form[g] = int(best.argmax())
            cols[g] = path[form[g]]
            total += float(best[form[g]])
            np.add.at(counts, (cols[g], runes[g][form[g]]), 1)
    return total / sum(order[g].shape[1] for g in pages)


def values(c: np.ndarray, plan: dict[str, list[int]], order: dict) -> np.ndarray:
    """Return the fit of each scope against the other pages."""
    return np.array([fit(c, ps, order) for ps in plan.values()])


def work(args: tuple) -> np.ndarray:
    """Compute the null values for one worker seed over within-page shuffles."""
    c, page, plan, order, seed, reps = args
    rng = np.random.default_rng(seed)
    back = np.argsort(np.argsort(page, kind="stable"))
    return np.array([values(c[np.lexsort((rng.random(len(c)), page))][back], plan, order) for _ in range(reps)])


def null(c: np.ndarray, page: np.ndarray, plan: dict, order: dict, seed: int) -> np.ndarray:
    """Run the within-page shuffle null across the process pool."""
    jobs = [(c, page, plan, order, seed + j, REPS // JOBS + 1) for j in range(JOBS)]
    with ProcessPoolExecutor(JOBS) as pool:
        return np.concatenate(list(pool.map(work, jobs)))


def plant(plain: np.ndarray, pages: list[int], order: dict, form: int, rng: np.random.Generator) -> np.ndarray:
    """One key restarts on each page of the scope; every second page reads it under form, with the skip rule."""
    out, key = plain.copy(), rng.integers(N, size=3000)
    for i, g in enumerate(pages):
        at = order[g][form if i % 2 else 0]
        out[at] = skipped(plain[at], key)[: len(at)]
    return out


def main() -> None:
    """Run the STAGE env stage: controls, plants or real."""
    stage = os.environ["STAGE"]
    rng = np.random.default_rng(5170)
    c, lay = s1.unsolved()
    plan, order, ctl = scope_pages(lay), orders(lay), s1.english_controls(lay)
    if stage == "plants":
        saved = np.load(b.OUT / "r517_null.npz")
        mu, sd, bar = saved["mu"], saved["sd"], float(saved["bar"])
        names = list(plan)
        plain = np.concatenate([np.array(w) for w in english()])[: len(c)]
        for j, (_name, ps) in enumerate(plan.items()):
            for form in range(4):
                zs = []
                for _ in range(PLANTS):
                    q = plant(plain, ps, order, form, rng)
                    zs.append((fit(q, ps, order) - mu[j]) / sd[j])
                hits = sum(z >= bar for z in zs)
                print(f"{names[j]} {FORMS[form]}: {hits}/{PLANTS}", np.round(zs, 1).tolist(), flush=True)
        return
    target = c if stage == "real" else ctl["C1 uniform key, skip"]
    if stage == "real":
        b.rules_clean("517")
    n = null(target, lay.page, plan, order, 51700 if stage == "real" else 51701)
    mu, sd = n.mean(axis=0), n.std(axis=0)
    bar = float(np.quantile(((n - mu) / sd).max(axis=1), 1 - ALPHA / GROUPS))
    if stage == "controls":
        np.savez(b.OUT / "r517_null.npz", mu=mu, sd=sd, bar=bar)
    z = (values(target, plan, order) - mu) / sd
    print(f"{stage}: bar {bar:.2f}", dict(zip(plan, z.round(2).tolist(), strict=True)), flush=True)


if __name__ == "__main__":
    main()
