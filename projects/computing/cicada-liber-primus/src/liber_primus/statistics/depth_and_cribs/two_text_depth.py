"""Round #518: two runs under one key read through a four-gram model; the rune difference lets one text fix the other,
so a beam over one text's context and the offset scores both (Mason et al. 2006). Unigram and bigram scoring cannot
reach a pair; scores are standardised on control pairs under unrelated keys. Stages: nulls, controls, plants, real.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.depth_and_cribs.two_text_depth
"""

import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit

from liber_primus.bounds.additive_keys.rarest_step_bound import english
from liber_primus.core import gematria as lp
from liber_primus.statistics.page_reuse import page_restart_depth as d
from liber_primus.statistics.shared_machinery import first_departure_battery as s1
from liber_primus.statistics.shared_machinery import page_alignment_battery as b

N, N3, JOBS, KEEP, SKIP = lp.N, lp.N**3, 11, 20000, float(np.log(1 / 30))
LOG29 = float(np.log(N))
ALPHA, GROUPS, PLANTS = 0.005, 3, 10
SHORT, LONG = 8, 40
GRID_SHORT, GRID_LONG = (70, 100, 135, 165, 200, 235, 270, 330), (360, 720, 1000, 1400, 1700, 1900)
REPS_SHORT, REPS_LONG = 600, 200
# First-page and second-page reading form, then whether the second page's key runs backward under forward plaintext.
PAIRS: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),
    (0, 1, 0),
    (0, 2, 0),
    (0, 3, 0),
    (1, 0, 0),
    (2, 0, 0),
    (3, 0, 0),
    (0, 3, 1),
)
# (negate both, sign): Vigenere both, Beaufort both, second Beaufort, first Beaufort.
SIGNS = ((1, 1), (-1, 1), (1, -1), (-1, -1))
SIGN_NAMES = ("VV", "BB", "VB", "BV")
_flat = np.concatenate([np.array(w) for w in english()]).astype(np.int64)
_solved = np.array([r for ws in lp.plain_segments() for w in ws for r in w], dtype=np.int64)
TRAIN, HELD = _flat[: len(_flat) // 2], _flat[len(_flat) // 2 :]
# Plants use the solved pages' second half: the novel alone leaves their style at a third of its per-pair z.
FIT, SOLVED = _solved[: len(_solved) // 2], np.tile(_solved[len(_solved) // 2 :], 12)


def language(flat: np.ndarray) -> np.ndarray:
    """Return log P(next | last three) as an N^4 array, each order backed off to the one below."""
    p = (np.bincount(flat, minlength=N) + 1.0) / (flat.size + N)
    for order in (2, 3, 4):
        grams = np.zeros(flat.size - order + 1, np.int64)
        for k in range(order):
            grams = grams * N + flat[k : flat.size - order + 1 + k]
        c = np.bincount(grams, minlength=N**order).astype(float).reshape(N ** (order - 1), N)
        back = np.tile(p.reshape(-1, N), (N ** (order - 1) // (p.size // N), 1))
        p = (c + 4 * back) / (c.sum(axis=1, keepdims=True) + 4)
    return np.log(p).ravel()


_corpus = np.concatenate([TRAIN, *[FIT] * 40])
LM, LM_BACK = language(_corpus), language(_corpus[::-1])


@njit(cache=True, fastmath=True)
def pair_score(a, b_, lma, lmb, sign, keep, band, skip):
    """Best path's mean gain per rune over uniform differences; offsets of b_ against a stay within band."""
    n, m, width = len(a), len(b_), 2 * band + 1
    n3 = N**3
    n2 = N * N
    size = width * n3
    empty = -1e18
    best = np.full(size, empty)
    other = np.zeros(size, np.int32)
    touched = np.zeros(size, np.int32)
    hyp_key = np.full(1, band * n3, np.int64)
    hyp_c2 = np.zeros(1, np.int32)
    hyp_s = np.zeros(1)
    done = 0
    for i in range(min(n, m)):
        t = 0
        for h in range(len(hyp_key)):
            key, c2, s = hyp_key[h], hyp_c2[h], hyp_s[h]
            o0, c1 = key // n3, key % n3
            for step in range(-1, 2):
                o = o0 + step
                if o < 0 or o >= width:
                    continue
                cost = s + (0.0 if step == 0 else skip)
                if step < 0:
                    k = o * n3 + c1
                    if cost > best[k]:
                        if best[k] == empty:
                            touched[t] = k
                            t += 1
                        best[k] = cost
                        other[k] = c2
                    continue
                j = i + o - band
                if j < 0 or j >= m:
                    continue
                diff = (a[i] - b_[j]) % N
                for p in range(N):
                    r = (p - diff) % N if sign > 0 else (diff - p) % N
                    v = cost + lma[c1 * N + p] + lmb[c2 * N + r] + 3.367295829986474
                    k = o * n3 + (c1 % n2) * N + p
                    if v > best[k]:
                        if best[k] == empty:
                            touched[t] = k
                            t += 1
                        best[k] = v
                        other[k] = (c2 % n2) * N + r
        if t == 0:
            break
        done += 1
        vals = best[touched[:t]]
        cut = np.partition(vals, t - keep)[t - keep] if t > keep else -1e17
        chosen = touched[:t][vals >= cut][:keep]
        hyp_key = chosen.astype(np.int64)
        hyp_c2 = other[chosen]
        hyp_s = best[chosen]
        best[touched[:t]] = empty
    return float(hyp_s.max() / max(done, 1))


def score(task: tuple) -> float:
    """Return the beam score of one page pair under the four-gram model, forward or backward."""
    a, b_, back, sign, band = task
    return pair_score(a, b_=b_, lma=LM, lmb=LM_BACK if back else LM, sign=sign, keep=KEEP, band=band, skip=SKIP)


def run(tasks: list[tuple]) -> np.ndarray:
    """Score the tasks in a process pool and return the scores as an array."""
    with ProcessPoolExecutor(JOBS) as pool:
        return np.array(list(pool.map(score, tasks, chunksize=8)))


def null_tasks(c: np.ndarray, *, grid: tuple, reps: int, band: int, rng: np.random.Generator) -> list[tuple]:
    """Pairs of control text from the two halves of the stream, so never under one key."""
    half, out = len(c) // 2, []
    for sign in (1, -1):
        for length in grid:
            for _ in range(reps):
                i, j = int(rng.integers(half - length)), half + int(rng.integers(len(c) - half - length))
                out.append((c[i : i + length], c[j : j + length], 0, sign, band))
    return out


def tail_bar(z: np.ndarray, *, tests: int, level: float) -> float:
    """Return the z where a Gumbel fit to the top 5% of pooled nulls puts one test's share of level."""
    cut = float(np.quantile(z, 0.95))
    beta = float((z[z > cut] - cut).mean())
    return cut + beta * float(np.log(0.05 * tests / level))


def rate(values: np.ndarray, grid: tuple, reps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per sign and length, since a Beaufort difference scores lower on unrelated text than a Vigenere one."""
    table = values.reshape(2, len(grid), reps)
    mu, sd = table.mean(axis=2), table.std(axis=2)
    return mu, sd, ((table - mu[..., None]) / sd[..., None]).ravel()


def zed(value, *, length, sign, grid: tuple, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Return the scores standardised by length-interpolated null mean and sd for each sign."""
    row = (np.asarray(sign) < 0).astype(int)
    m = np.array([np.interp(length, grid, mu[k]) for k in (0, 1)])
    s = np.array([np.interp(length, grid, sd[k]) for k in (0, 1)])
    at = np.arange(len(value))
    return (value - m[row, at]) / s[row, at]


def signs(tasks: list[tuple]) -> np.ndarray:
    """Return the sign of each task."""
    return np.array([t[3] for t in tasks])


def section_pairs(plan: dict[str, list[int]]) -> list[tuple[str, int, int]]:
    """Return every ordered page pair within each section as (section, first, second)."""
    return [(name, g, h) for name, ps in plan.items() for i, g in enumerate(ps) for h in ps[i + 1 :]]


def pair_tasks(c: np.ndarray, *, order: dict, pairs: list) -> tuple[list[tuple], np.ndarray]:
    """Return one task per pair, form and sign, and the overlap each is scored over."""
    tasks, length = [], []
    for _, g, h in pairs:
        for fa, fb, back in PAIRS:
            x, y = c[order[g][fa]], c[order[h][fb]]
            for neg, sign in SIGNS:
                tasks.append(((neg * x) % N, (neg * y) % N, back, sign, SHORT))
                length.append(min(len(x), len(y)))
    return tasks, np.array(length)


def section_stat(z: np.ndarray, *, pairs: list, plan: dict) -> dict[str, float]:
    """Mean over a section's page pairs of the best form and sign's z."""
    best = z.reshape(len(pairs), -1).max(axis=1)
    names = np.array([p[0] for p in pairs])
    return {name: float(best[names == name].mean()) for name in plan}


def section_bars(z: np.ndarray, *, plan: dict, rng: np.random.Generator, draws: int = 200000) -> np.ndarray:
    """Null of the largest standardised section mean, drawing each variant from the pooled nulls independently."""
    variants = len(PAIRS) * len(SIGNS)
    sizes = [len(ps) * (len(ps) - 1) // 2 for ps in plan.values()]
    table = np.array([rng.choice(z, (draws, s, variants)).max(axis=2).mean(axis=1) for s in sizes]).T
    return table


def fold_tasks(c: np.ndarray, *, spans: dict[str, np.ndarray], band: int) -> tuple[list[tuple], np.ndarray, list[str]]:
    """Key mirrored about the middle of a span: first half forward, second half backward, Vigenere then Beaufort."""
    tasks, length, names = [], [], []
    for name, idx in spans.items():
        half = len(idx) // 2
        x, y = c[idx[:half]], c[idx[::-1][:half]]
        for neg in (1, -1):
            tasks.append(((neg * x) % N, (neg * y) % N, 1, 1, band))
            length.append(half)
            names.append(name)
    return tasks, np.array(length), names


def enciphered(p: np.ndarray, *, key: np.ndarray, sign: int) -> np.ndarray:
    """The doublet-avoiding skip rule at 81%, Vigenere for sign 1, Beaufort for sign -1."""
    rng, out, j = np.random.default_rng(int(key[0]) * 7919 + int(key[1])), [], 0
    for x in p.tolist():
        y = (x + int(key[j])) % N if sign > 0 else (int(key[j]) - x) % N
        j += 1
        if out and y == out[-1] and rng.random() < 0.81:
            y = (x + int(key[j])) % N if sign > 0 else (int(key[j]) - x) % N
            j += 1
        out.append(y)
    return np.array(out)


def plant_pages(text, *, ps, order, form, beaufort, back, rng):
    """One key restarts on each page; pages hold each page's runes in key order, odd ones under the given variant."""
    out, key, pages = {}, rng.integers(N, size=4000), {}
    at = int(rng.integers(len(text) - 4000))
    for i, g in enumerate(ps):
        n = order[g].shape[1]
        odd = bool(i % 2)
        p, at = text[at : at + n], (at + n) % (len(text) - 4000)
        pages[g] = enciphered(p[::-1] if odd and back else p, key=key[: 3 * n], sign=-1 if odd and beaufort else 1)
        out[g] = (3 if odd and back else form if odd else 0, -1 if odd and beaufort else 1, 1 if odd and back else 0)
    return pages, out


def plant_stat(pages, *, how, ps, mu, sd, pool, rng):
    """A plant's section mean, scored on its true form and sign only, and a null draw on pairs no variant covers."""
    tasks, length, free = [], [], 0
    for i, g in enumerate(ps):
        for h in ps[i + 1 :]:
            one, two = (h, g) if how[g][2] else (g, h)
            fa, sa, _ = how[one]
            fb, sb, back = how[two]
            if (fa, fb, back) not in PAIRS or (fa != 0 and fb != 0):
                free += 1
                continue
            neg, sign = {(1, 1): (1, 1), (-1, -1): (-1, 1), (1, -1): (1, -1), (-1, 1): (-1, -1)}[(sa, sb)]
            x, y = (neg * pages[one]) % N, (neg * pages[two]) % N
            tasks.append((x, y, back, sign, SHORT))
            length.append(min(len(x), len(y)))
    z = zed(run(tasks), length=np.array(length), sign=signs(tasks), grid=GRID_SHORT, mu=mu, sd=sd)
    variants = len(PAIRS) * len(SIGNS)
    z = np.maximum(z, rng.choice(pool, (len(z), variants - 1)).max(axis=1))
    extra = rng.choice(pool, (free, variants)).max(axis=1)
    return float(np.concatenate([z, extra]).mean())


def fold_plant(text, *, n, sign, rng):
    """A key mirrored about a span's middle; the second half keeps forward plaintext, so it reads backward here."""
    key, at = rng.integers(N, size=n + 8), int(rng.integers(len(text) - n))
    half = n // 2
    x = enciphered(text[at : at + half], key=key, sign=sign)
    y = enciphered(text[at + half : at + 2 * half][::-1], key=key, sign=sign)
    return x, y


def spans(order: dict, plan: dict) -> tuple[dict, dict]:
    """Return the rune order of each page and of each section as its pages joined."""
    pages = {str(g): order[g][0] for ps in plan.values() for g in ps}
    return pages, {name: np.concatenate([order[g][0] for g in ps]) for name, ps in plan.items()}


def stage_nulls(ctl: np.ndarray, *, rng: np.random.Generator, plan: dict) -> None:
    """Score control pairs under unrelated keys and save the null rates and section bars."""
    short = run(null_tasks(ctl, grid=GRID_SHORT, reps=REPS_SHORT, band=SHORT, rng=rng))
    long_ = run(null_tasks(ctl, grid=GRID_LONG, reps=REPS_LONG, band=LONG, rng=rng))
    mu, sd, pool = rate(short, GRID_SHORT, REPS_SHORT)
    mul, sdl, pool_l = rate(long_, GRID_LONG, REPS_LONG)
    table = section_bars(pool, plan=plan, rng=rng)
    tmu, tsd = table.mean(axis=0), table.std(axis=0)
    bar = float(np.quantile(((table - tmu) / tsd).max(axis=1), 1 - ALPHA / GROUPS))
    np.savez(
        b.OUT / "r518_null.npz", mu=mu, sd=sd, pool=pool, mul=mul, sdl=sdl, pool_l=pool_l, tmu=tmu, tsd=tsd, bar=bar
    )
    print("short mean by sign", mu.round(3).tolist(), "sd", sd.round(3).tolist())
    print("long mean by sign", mul.round(3).tolist(), "sd", sdl.round(3).tolist())
    print(f"section bar {bar:.2f}", "z tails", np.quantile(pool, [0.5, 0.99, 0.999]).round(2).tolist(), flush=True)


def long_tasks(c: np.ndarray, sect: dict) -> tuple[list[tuple], np.ndarray, list[str]]:
    """A key restarts on each section and runs on through its pages: every section pair, forward or key backward."""
    tasks, length, names, keys = [], [], [], list(sect)
    for i, g in enumerate(keys):
        for h in keys[i + 1 :]:
            x = c[sect[g]]
            for back in (0, 1):
                y = c[sect[h]][::-1] if back else c[sect[h]]
                for (neg, sign), tag in zip(SIGNS, SIGN_NAMES, strict=True):
                    tasks.append(((neg * x) % N, (neg * y) % N, back, sign, LONG))
                    length.append(min(len(x), len(y)))
                    names.append(f"{g}|{h}|{'back' if back else 'fwd'}|{tag}")
    return tasks, np.array(length), names


def page_folds(z: np.ndarray, *, names: np.ndarray, plan: dict, pool: np.ndarray) -> None:
    """Mean z over a scope's pages, each sign apart, scaled by its page count against a shared bar."""
    rng = np.random.default_rng(5181)
    sizes = [len(ps) for ps in plan.values()] + [len(names) // 2]
    sd = pool.std()
    table = np.concatenate([rng.choice(pool, (200000, s)).mean(axis=1, keepdims=True) * s**0.5 / sd for s in sizes], 1)
    bar = float(np.quantile(np.tile(table, 2).max(axis=1), 1 - ALPHA / GROUPS / 2))
    scopes = {name: [str(g) for g in ps] for name, ps in plan.items()} | {"book": list(names[::2])}
    for tag, part in (("Vigenere", z[::2]), ("Beaufort", z[1::2])):
        out = {k: round(float(part[np.isin(names[::2], v)].mean() * len(v) ** 0.5 / sd), 2) for k, v in scopes.items()}
        print(f"P2 page folds {tag}, bar {bar:.2f}", out, flush=True)


def stage_score(c: np.ndarray, *, plan: dict, order: dict, saved: dict) -> None:
    """Score a text on every test; shared by the control run and the real run."""
    pairs = section_pairs(plan)
    tasks, length = pair_tasks(c, order=order, pairs=pairs)
    z = zed(run(tasks), length=length, sign=signs(tasks), grid=GRID_SHORT, mu=saved["mu"], sd=saved["sd"])
    print(f"all pair z: mean {z.mean():.3f}, sd {z.std():.3f}, largest {z.max():.2f}", flush=True)
    stat = section_stat(z, pairs=pairs, plan=plan)
    std = (np.array(list(stat.values())) - saved["tmu"]) / saved["tsd"]
    print(f"P1 bar {float(saved['bar']):.2f}", dict(zip(plan, std.round(2).tolist(), strict=True)), flush=True)
    pages, sect = spans(order, plan)
    t, n, names = fold_tasks(c, spans=pages, band=SHORT)
    zf = zed(run(t), length=n, sign=signs(t), grid=GRID_SHORT, mu=saved["mu"], sd=saved["sd"])
    t, n, names_s = fold_tasks(c, spans=sect, band=LONG)
    zs = zed(run(t), length=n, sign=signs(t), grid=GRID_LONG, mu=saved["mul"], sd=saved["sdl"])
    page_folds(zf, names=np.array(names), plan=plan, pool=saved["pool"])
    bar = tail_bar(saved["pool_l"], tests=len(zs), level=ALPHA / GROUPS / 2)
    print(
        f"P2 section folds bar {bar:.2f}",
        dict(zip(names_s[::2], zs.reshape(-1, 2).max(axis=1).round(2).tolist(), strict=True)),
        flush=True,
    )
    t, n, names_l = long_tasks(c, sect)
    zl = zed(run(t), length=n, sign=signs(t), grid=GRID_LONG, mu=saved["mul"], sd=saved["sdl"])
    top = np.argsort(-zl)[:5]
    bar = tail_bar(saved["pool_l"], tests=len(zl), level=ALPHA / GROUPS)
    print(
        f"P3 bar {bar:.2f}, mean z {zl.mean():.3f}, sd {zl.std():.3f}",
        [(names_l[i], round(float(zl[i]), 2)) for i in top],
        flush=True,
    )


def stage_plants(which: str, plan: dict, order: dict, saved: dict, rng: np.random.Generator) -> None:
    """Plants on the solved pages' held-out half; the novel stage repeats the forward cell on the novel for scale."""
    mu, sd, pool, bar = saved["mu"], saved["sd"], saved["pool"], float(saved["bar"])
    cells = [("V", 0, 0, 0), ("V", 1, 0, 0), ("V", 2, 0, 0), ("V", 3, 0, 0), ("mixed", 0, 1, 0), ("key back", 0, 0, 1)]
    text = HELD if which == "novel" else SOLVED
    if which in ("sections", "novel"):
        for j, (name, ps) in enumerate(plan.items()):
            for tag, form, beaufort, back in cells[:1] if which == "novel" else cells:
                zs = []
                for _ in range(PLANTS):
                    pages, how = plant_pages(text, ps=ps, order=order, form=form, beaufort=beaufort, back=back, rng=rng)
                    zs.append(
                        (plant_stat(pages, how=how, ps=ps, mu=mu, sd=sd, pool=pool, rng=rng) - saved["tmu"][j])
                        / saved["tsd"][j]
                    )
                print(
                    f"{which} {name} {tag} form {form}: {sum(z >= bar for z in zs)}/{PLANTS}",
                    np.round(zs, 1).tolist(),
                    flush=True,
                )
    if which == "long":
        _, sect = spans(order, plan)
        fold_bar = tail_bar(saved["pool_l"], tests=2 * len(sect), level=ALPHA / GROUPS / 2)
        run_bar = tail_bar(saved["pool_l"], tests=8 * len(sect) * (len(sect) - 1) // 2, level=ALPHA / GROUPS)
        print(f"fold bar {fold_bar:.2f}, run-on bar {run_bar:.2f}", flush=True)
        for name, idx in sect.items():
            n = len(idx)
            tasks = [(*fold_plant(text, n=n, sign=1, rng=rng), 1, 1, LONG) for _ in range(PLANTS)]
            z = zed(
                run(tasks),
                length=np.full(PLANTS, n // 2),
                sign=signs(tasks),
                grid=GRID_LONG,
                mu=saved["mul"],
                sd=saved["sdl"],
            )
            print(f"fold {name}: {sum(z >= fold_bar)}/{PLANTS}", z.round(1).tolist(), flush=True)
        names = list(sect)
        for g, h in itertools.pairwise(names):
            tasks = []
            for _ in range(PLANTS):
                key = rng.integers(N, size=6000)
                at, bt = rng.integers(len(text) - 4000, size=2)
                x = enciphered(text[at : at + len(sect[g])], key=key, sign=1)
                y = enciphered(text[bt : bt + len(sect[h])], key=key, sign=1)
                tasks.append((x, y, 0, 1, LONG))
            n = min(len(sect[g]), len(sect[h]))
            z = zed(
                run(tasks),
                length=np.full(PLANTS, n),
                sign=signs(tasks),
                grid=GRID_LONG,
                mu=saved["mul"],
                sd=saved["sdl"],
            )
            print(f"run on {g} and {h}: {sum(z >= run_bar)}/{PLANTS}", z.round(1).tolist(), flush=True)
    if which == "folds":
        pages, _ = spans(order, plan)
        for sign, tag in ((1, "Vigenere"), (-1, "Beaufort")):
            zs = []
            for _ in range(PLANTS):
                tasks, n = [], []
                for m in (len(v) for v in pages.values()):
                    x, y = fold_plant(text, n=m, sign=sign, rng=rng)
                    tasks.append(((sign * x) % N, (sign * y) % N, 1, 1, SHORT))
                    n.append(m // 2)
                z = zed(run(tasks), length=np.array(n), sign=signs(tasks), grid=GRID_SHORT, mu=mu, sd=sd)
                zs.append(float(z.mean() * len(z) ** 0.5 / pool.std()))
            print(f"page folds, book, {tag}", np.round(zs, 2).tolist(), flush=True)


def main() -> None:
    """Run the STAGE env stage of the two-text depth test: nulls, controls, plants or real."""
    stage = os.environ["STAGE"]
    rng = np.random.default_rng(5180)
    c, lay = s1.unsolved()
    plan, order = d.scope_pages(lay), d.orders(lay)
    ctl = s1.english_controls(lay)["C1 uniform key, skip"]
    if stage == "nulls":
        stage_nulls(ctl, rng=rng, plan=plan)
        return
    saved = np.load(b.OUT / "r518_null.npz")
    if stage == "real":
        b.rules_clean("518")
    if stage in ("real", "controls"):
        stage_score(c if stage == "real" else ctl, plan=plan, order=order, saved=saved)
        return
    stage_plants(stage, plan, order, saved, rng)


if __name__ == "__main__":
    main()
