"""Round #521: cribs pinned inside the depth beam. A crib sits where its word lengths equal a run of a page's cipher
words; a key restarting per page lets it fix the other pages' plaintext there, give or take skip drift. Partners are
scored under r519's model with a beam over the offset; nulls use pages of other sections.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.depth_and_cribs.crib_placement
"""

import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit

from liber_primus.bounds.additive_keys.rarest_step_bound import words
from liber_primus.core import gematria as lp
from liber_primus.keysearch.cribs_and_gates import heading_cribs as r225
from liber_primus.keysearch.cribs_and_gates import solved_sentence_cribs as r277
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.depth_and_cribs import depth_rerun_tuned_model as r519
from liber_primus.statistics.depth_and_cribs import two_text_depth as p
from liber_primus.statistics.page_reuse import page_restart_depth as d
from liber_primus.statistics.shared_machinery import page_alignment_battery as b

N, BAND, MIN_WORDS, MIN_RUNES = lp.N, 8, 3, 8  # one word's length alone places a crib too freely
# Community cribs for 54-55 and jbo's notes, beside the solved headings and #008's phrases.
EXTRA = ("A DIRECTION", "A TEXTBOOK", "KNOW THIS", "AN END")
SIGNS = ((1, 1), (-1, 1), (1, -1), (-1, -1))
PLANTS, PLANT_RUNES = 10, (10, 16, 24)


@njit(cache=True, fastmath=True)
def crib_score(crib, a, b_, base, lmb, sign, band, skip):
    """Best path's total gain over uniform for b_'s plaintext, a's fixed to the crib; b_ starts base runes before it."""
    n, m, width = len(crib), len(b_), 2 * band + 1
    n3 = N**3
    best = np.full(width * n3, -1e18)
    nxt = np.full(width * n3, -1e18)
    for o in range(width):
        best[o * n3] = 0.0
    for i in range(n):
        nxt[:] = -1e18
        for k in np.flatnonzero(best > -1e17):
            o0, c2 = k // n3, k % n3
            s = best[k]
            for step in range(-1, 2):
                o = o0 + step
                if o < 0 or o >= width:
                    continue
                cost = s + (0.0 if step == 0 else skip)
                if step < 0:
                    if cost > nxt[o * n3 + c2]:
                        nxt[o * n3 + c2] = cost
                    continue
                j = i + o - band + base
                if j < 0 or j >= m:
                    continue
                diff = (a[i] - b_[j]) % N
                r = (crib[i] - diff) % N if sign > 0 else (diff - crib[i]) % N
                v = cost + lmb[c2 * N + r] + 3.367295829986474
                kk = o * n3 + (c2 % (N * N)) * N + r
                if v > nxt[kk]:
                    nxt[kk] = v
        best, nxt = nxt, best
    return float(best.max())


def crib_list() -> dict[str, list[list[int]]]:
    """Solved sentences of three words or more, the headings, #008's phrases and the extra cribs, two words or more."""
    out = {}
    for n, i in enumerate(lp.SOLVED_PLAIN):
        ws, text, at = lp.plain_segments()[n], r277.TEXTS[i].replace("/", ""), 0
        for sent in re.split(r"\.", text):
            count = len([w for w in re.split(r"[-&§%$\s]+", sent) if any(ch in lp.IDX for ch in w)])
            if count >= MIN_WORDS and sum(len(w) for w in ws[at : at + count]) >= MIN_RUNES:
                out[f"solved {n}.{at}"] = ws[at : at + count]
            at += count
    for phrase in (*r225.HEADINGS, *k1.PHRASES, *EXTRA):
        out[phrase] = [w for w in words(phrase) if w]
    return {k: ws for k, ws in out.items() if len(ws) >= 2 and sum(map(len, ws)) >= MIN_RUNES}


def page_words(lay, *, order: dict) -> dict[int, list[tuple[int, int]]]:
    """Each page's words as (start index in forward order, length)."""
    out = {}
    for g, forms in order.items():
        idx = forms[0]
        starts = np.flatnonzero(lay.word_start[idx] | (np.arange(len(idx)) == 0))
        ends = np.r_[starts[1:], len(idx)]
        out[g] = list(zip(starts.tolist(), (ends - starts).tolist(), strict=True))
    return out


def placements(cribs: dict, *, pw: dict) -> list[tuple[str, int, int]]:
    """(crib, page, start) wherever the crib's word lengths equal a run of the page's words."""
    out = []
    for name, ws in cribs.items():
        need = [len(w) for w in ws]
        for g, wl in pw.items():
            lens = [n for _, n in wl]
            for k in range(len(lens) - len(need) + 1):
                if lens[k : k + len(need)] == need:
                    out.append((name, g, wl[k][0]))
    return out


def stretch(c: np.ndarray, order: dict, g: int, at: int, n: int) -> tuple[np.ndarray, int]:
    """A page's cipher from band runes before at to band after at + n, and how far before at it starts."""
    idx = order[g][0]
    lo = max(0, at - BAND)
    return c[idx[lo : min(len(idx), at + n + BAND)]], at - lo


def score(task: tuple) -> float:
    """Score one crib placement against its partner stretch under the tuned model."""
    crib, a, b_, sign, base = task
    return crib_score(crib, a=a, b_=b_, base=base, lmb=r519.LM, sign=sign, band=BAND, skip=p.SKIP)


def run(tasks: list[tuple]) -> np.ndarray:
    """Score the task tuples across the process pool and return the scores as an array."""
    with ProcessPoolExecutor(p.JOBS) as pool:
        return np.array(list(pool.map(score, tasks, chunksize=64)))


def tasks_for(c, *, order, plan, cribs, places, partners_of):
    """One task per placement, partner page and sign, with the placement index of each."""
    tasks, owner = [], []
    for pi, (name, g, at) in enumerate(places):
        crib = np.array([r for w in cribs[name] for r in w], dtype=np.int64)
        a = c[order[g][0][at : at + len(crib)]]
        if len(a) < len(crib):
            continue
        for h in partners_of(g):
            if order[h].shape[1] < at + len(crib):
                continue
            seg, base = stretch(c, order, h, at, len(crib))
            for neg, sign in SIGNS:
                tasks.append((crib, (neg * a) % N, (neg * seg) % N, sign, base))
                owner.append((pi, h, len(crib)))
    return tasks, owner


def by_length(null: np.ndarray, *, nl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Null mean and sd per crib length, pooling lengths within two runes."""
    top = int(nl.max()) + 1
    mu, sd = np.zeros(top + 64), np.ones(top + 64)
    for n in range(1, top + 64):
        near = np.abs(nl - min(n, top - 1)) <= 2
        if near.any():
            mu[n], sd[n] = null[near].mean(), null[near].std()
    return mu, sd


def placement_stat(z: np.ndarray, *, owner: list) -> dict[tuple[int, int], float]:
    """Per placement and sign, the partners' z summed over the root of their number."""
    acc: dict[tuple[int, int], list[float]] = {}
    for k, (pi, _, _) in enumerate(owner):
        acc.setdefault((pi, k % 4), []).append(z[k])
    return {key: float(np.sum(v) / np.sqrt(len(v))) for key, v in acc.items()}


def bar_from_null(zn: np.ndarray, *, owner_n: list, owner: list, rng: np.random.Generator, reps: int = 2000) -> float:
    """Largest placement statistic with each placement's partners drawn from its other-section null z."""
    pools: dict[tuple[int, int], list[float]] = {}
    for k, (pi, _, _) in enumerate(owner_n):
        pools.setdefault((pi, k % 4), []).append(zn[k])
    sizes: dict[tuple[int, int], int] = {}
    for k, (pi, _, _) in enumerate(owner):
        sizes[(pi, k % 4)] = sizes.get((pi, k % 4), 0) + 1
    top = np.full(reps, -np.inf)
    for key, h in sizes.items():
        if key in pools:
            top = np.maximum(top, rng.choice(np.array(pools[key]), (reps, h)).sum(axis=1) / np.sqrt(h))
    return float(np.quantile(top, 1 - 0.005))


def design(c: np.ndarray, *, lay) -> tuple[list, list, list, list, list]:
    """Placements by LP2's word lengths, then partner tasks in the same section and null tasks in the others."""
    plan, order = d.scope_pages(lay), d.orders(lay)
    section = {g: name for name, ps in plan.items() for g in ps}
    cribs, pw = crib_list(), page_words(lay, order=order)
    places = placements(cribs, pw={g: v for g, v in pw.items() if g in section})
    same = {g: [h for h in plan[section[g]] if h != g] for g in section}
    others = {g: [h for h in section if section[h] != section[g]] for g in section}
    t, owner = tasks_for(c, order=order, plan=plan, cribs=cribs, places=places, partners_of=same.__getitem__)
    tn, owner_n = tasks_for(c, order=order, plan=plan, cribs=cribs, places=places, partners_of=others.__getitem__)
    print(f"cribs {len(cribs)}, placements {len(places)}, partner tasks {len(t)}, null tasks {len(tn)}", flush=True)
    return places, t, owner, tn, owner_n


def nulls(c: np.ndarray, lay, out: str) -> dict:
    """Score the null placements on other sections and save their per-length mean and sd."""
    places, t, owner, tn, owner_n = design(c, lay=lay)
    null = run(tn)
    nl = np.array([o[2] for o in owner_n])
    mu, sd = by_length(null, nl=nl)
    zn = (null - mu[nl]) / sd[nl]
    bar = bar_from_null(zn, owner_n=owner_n, owner=owner, rng=np.random.default_rng(5210))
    np.savez(b.OUT / out, mu=mu, sd=sd, bar=bar)
    print(f"bar {bar:.2f}; null z tails {np.quantile(zn, [0.5, 0.99, 0.999]).round(2).tolist()}", flush=True)
    return {"mu": mu, "sd": sd, "bar": bar, "places": places, "t": t, "owner": owner}


def report(c: np.ndarray, *, saved: dict) -> None:
    """Standardise the real placements against the saved nulls and print the top statistics."""
    real = run(saved["t"])
    rl = np.array([o[2] for o in saved["owner"]])
    z = (real - saved["mu"][rl]) / saved["sd"][rl]
    stat = placement_stat(z, owner=saved["owner"])
    top = sorted(stat.items(), key=lambda kv: -kv[1])[:8]
    names = ("VV", "BB", "VB", "BV")
    print(f"bar {float(saved['bar']):.2f}; partner z mean {z.mean():.3f}, sd {z.std():.3f}, largest {z.max():.2f}")
    print("top placements:", [(saved["places"][pi], names[sg], round(v, 2)) for (pi, sg), v in top], flush=True)


def plant(text: np.ndarray, ps: list[int], order: dict, rng: np.random.Generator) -> tuple[dict, dict]:
    """One key restarting on each page, forward Vigenere, over one unbroken stretch; returns cipher and plain pages."""
    sizes = [order[g].shape[1] for g in ps]
    key, at = rng.integers(N, size=4000), int(rng.integers(len(text) - sum(sizes) + 1))
    pages, plain = {}, {}
    for g, n in zip(ps, sizes, strict=True):
        plain[g] = text[at : at + n]
        pages[g] = p.enciphered(plain[g], key=key[: 3 * n], sign=1)
        at += n
    return pages, plain


def stage_plants(lay, saved: dict) -> None:
    """The crib is the true plaintext at a random place on one page; the partners are the section's other pages."""
    rng = np.random.default_rng(5211)
    plan, order = d.scope_pages(lay), d.orders(lay)
    texts = {"novel": p.HELD, "Burton": r519.BURTON, "solved": p._solved[len(p._solved) // 2 :]}
    for style, text in texts.items():
        if os.environ.get("STYLE", style) != style:
            continue
        for name, ps in plan.items():
            if sum(order[g].shape[1] for g in ps) > len(text):
                print(f"{style} {name}: void, text too short", flush=True)
                continue
            for n in PLANT_RUNES:
                zs = []
                for _ in range(PLANTS):
                    pages, plain = plant(text, ps, order, rng)
                    g = ps[int(rng.integers(len(ps)))]
                    at = int(rng.integers(BAND, min(len(pages[h]) for h in ps) - n - BAND))
                    tasks = []
                    for h in ps:
                        if h != g:
                            lo = at - BAND
                            tasks.append(
                                (plain[g][at : at + n], pages[g][at : at + n], pages[h][lo : at + n + BAND], 1, BAND)
                            )
                    v = (run(tasks) - saved["mu"][n]) / saved["sd"][n]
                    zs.append(float(v.sum() / np.sqrt(len(v))))
                hits = sum(z >= float(saved["bar"]) for z in zs)
                print(f"{style} {name} crib {n} runes: {hits}/{PLANTS}", np.round(zs, 1).tolist(), flush=True)


def main() -> None:
    """Run the STAGE env stage: nulls or real."""
    stage = os.environ["STAGE"]
    c, lay = p.s1.unsolved()
    ctl = p.s1.english_controls(lay)["C1 uniform key, skip"]
    if stage == "nulls":
        nulls(c, lay, "r521_null.npz")
        return
    if stage == "controls":
        report(ctl, saved=nulls(ctl, lay, "r521_null_ctl.npz"))
        return
    if stage == "plants":
        stage_plants(lay, dict(np.load(b.OUT / "r521_null.npz")))
        return
    if stage == "real":
        b.rules_clean("521")
        saved = dict(np.load(b.OUT / "r521_null.npz"))
        places, t, owner, _, _ = design(c, lay=lay)
        report(c, saved=saved | {"places": places, "t": t, "owner": owner})


if __name__ == "__main__":
    main()
