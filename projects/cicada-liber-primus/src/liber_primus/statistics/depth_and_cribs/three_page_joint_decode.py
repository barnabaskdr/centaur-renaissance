"""Round #527: three pages of a section decoded jointly under one key, as Mason et al. (2006) decode a two-time pad.
The first page's plaintext fixes the other two, so a beam scores a hypothesis that must read on all three. Each
consecutive triple gets a z against control triples. Stages: nulls, controls, plants, real.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.depth_and_cribs.three_page_joint_decode
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit

from liber_primus.statistics.depth_and_cribs import depth_rerun_tuned_model as r519
from liber_primus.statistics.depth_and_cribs import depth_style_model as st
from liber_primus.statistics.depth_and_cribs import two_text_depth as p
from liber_primus.statistics.page_reuse import page_restart_depth as d
from liber_primus.statistics.shared_machinery import first_departure_battery as s1
from liber_primus.statistics.shared_machinery import page_alignment_battery as b

N, BAND, KEEP, REPS, ALPHA, PLANTS = p.N, 6, 6000, 200, 0.005, 10
GRID = (70, 100, 135, 165, 200, 235, 270, 330)
# Partner signs relative to the first page; negating all three ciphertexts covers the first page's own sign.
FORMS = ((1, 1), (1, -1), (-1, 1), (-1, -1))
NULL = b.OUT / "r527_null.npz"
_store = np.load(st.STORE)
LM = _store["lm"]


@njit(cache=True, fastmath=True)
def triple_score(a, x, y, lm, sx, sy, keep, band, skip):
    """Best joint path's mean gain per first-page rune over uniform; x's and y's offsets drift within band."""
    n, width = len(a), 2 * band + 1
    n3, n2 = N**3, N * N
    hk = np.full(1, (band * width + band) * n3, np.int64)
    hx, hy, hs = np.zeros(1, np.int64), np.zeros(1, np.int64), np.zeros(1)
    nk = np.empty(keep * 5 * N, np.int64)
    nx, ny, ns = np.empty(keep * 5 * N, np.int64), np.empty(keep * 5 * N, np.int64), np.empty(keep * 5 * N)
    done = 0
    for i in range(n):
        t = 0
        for h in range(len(hk)):
            o, ca = hk[h] // n3, hk[h] % n3
            ox0, oy0 = o // width, o % width
            for mv in range(5):
                ox, oy = ox0 + (mv == 1) - (mv == 3), oy0 + (mv == 2) - (mv == 4)
                if ox < 0 or ox >= width or oy < 0 or oy >= width:
                    continue
                s = hs[h] + (0.0 if mv == 0 else skip)
                if mv >= 3:
                    nk[t], nx[t], ny[t], ns[t] = (ox * width + oy) * n3 + ca, hx[h], hy[h], s
                    t += 1
                    continue
                jx, jy = i + ox - band, i + oy - band
                if jx < 0 or jx >= len(x) or jy < 0 or jy >= len(y):
                    continue
                dx, dy = (a[i] - x[jx]) % N, (a[i] - y[jy]) % N
                for q in range(N):
                    rx = (q - dx) % N if sx > 0 else (dx - q) % N
                    ry = (q - dy) % N if sy > 0 else (dy - q) % N
                    nk[t] = (ox * width + oy) * n3 + (ca % n2) * N + q
                    nx[t], ny[t] = (hx[h] % n2) * N + rx, (hy[h] % n2) * N + ry
                    ns[t] = s + lm[ca * N + q] + lm[hx[h] * N + rx] + lm[hy[h] * N + ry] + 3 * 3.367295829986474
                    t += 1
        if t == 0:
            break
        done += 1
        top = np.argpartition(-ns[:t], keep)[:keep] if t > keep else np.arange(t)
        hk, hx, hy, hs = nk[top].copy(), nx[top].copy(), ny[top].copy(), ns[top].copy()
    return float(hs.max() / max(done, 1))


def score(task: tuple) -> float:
    """Score one page triple by a joint beam under one key."""
    a, x, y, sx, sy = task
    m = min(len(a), len(x), len(y))
    return triple_score(a[:m], x=x[:m], y=y[:m], lm=LM, sx=sx, sy=sy, keep=KEEP, band=BAND, skip=p.SKIP)


def run(tasks: list[tuple]) -> np.ndarray:
    """Score the task tuples across the process pool and return the scores as an array."""
    with ProcessPoolExecutor(p.JOBS) as pool:
        return np.array(list(pool.map(score, tasks, chunksize=4)))


def triples(c: np.ndarray, plan: dict, order: dict) -> tuple[list[tuple], list[str], np.ndarray, np.ndarray]:
    """Every consecutive page triple of each section, under each sign form and both first-page signs."""
    tasks, names, length, form = [], [], [], []
    for sect, ps in plan.items():
        for k in range(len(ps) - 2):
            pages = [c[order[g][0]] for g in ps[k : k + 3]]
            for neg in (1, -1):
                for f, (sx, sy) in enumerate(FORMS):
                    tasks.append((*tuple(neg * q % N for q in pages), sx, sy))
                    names.append(f"{sect}|{ps[k]}-{ps[k + 2]}|{'VB'[neg < 0]}{sx:+d}{sy:+d}")
                    length.append(min(len(q) for q in pages))
                    form.append(f)
    return tasks, names, np.array(length), np.array(form)


def zed(value: np.ndarray, *, length: np.ndarray, form: np.ndarray, saved) -> np.ndarray:
    """Standardise triple scores against the null mean and sd interpolated at each length and form."""
    mu = np.array([np.interp(n, GRID, saved["mu"][f]) for n, f in zip(length, form, strict=True)])
    sd = np.array([np.interp(n, GRID, saved["sd"][f]) for n, f in zip(length, form, strict=True)])
    return (value - mu) / sd


def stage_nulls(ctl: np.ndarray, *, tests: int, rng: np.random.Generator) -> None:
    """Score control triples never under one key and save the null mean and sd per form."""
    third, tasks = len(ctl) // 3, []
    for sx, sy in FORMS:
        for n in GRID:
            for _ in range(REPS):
                at = [k * third + int(rng.integers(third - n)) for k in range(3)]
                tasks.append((*tuple(ctl[s : s + n] for s in at), sx, sy))
    table = run(tasks).reshape(len(FORMS), len(GRID), REPS)
    mu, sd = table.mean(axis=2), table.std(axis=2)
    pool = ((table - mu[..., None]) / sd[..., None]).ravel()
    bar = p.tail_bar(pool, tests=tests, level=ALPHA)
    np.savez(NULL, mu=mu, sd=sd, pool=pool, bar=bar)
    print(f"{len(tasks)} null triples; bar {bar:.2f} for {tests} tests", flush=True)
    print(
        "z tails", np.quantile(pool, [0.5, 0.99, 0.999]).round(2).tolist(), "mean by form", mu.mean(1).round(3).tolist()
    )


def stage_score(c: np.ndarray, *, plan: dict, order: dict, saved) -> None:
    """Score every consecutive triple of each section and print the z against the bar."""
    tasks, names, length, form = triples(c, plan, order)
    z = zed(run(tasks), length=length, form=form, saved=saved)
    top = np.argsort(-z)[:5]
    print(
        f"triple z mean {z.mean():.3f}, sd {z.std():.3f}, largest {z.max():.2f} against bar {float(saved['bar']):.2f}"
    )
    print([(names[i], round(float(z[i]), 2)) for i in top], flush=True)


def stage_plants(style: str, plan: dict, order: dict, saved, rng: np.random.Generator) -> None:
    """One key restarting on each page, forward Vigenere with the skip rule, on a random triple of each section."""
    text = {"solved": p.SOLVED[: len(p.SOLVED) // 12], "Burton": r519.BURTON, "novel": p.HELD}[style]
    bar = float(saved["bar"])
    for sect, ps in plan.items():
        tasks, length = [], []
        for _ in range(PLANTS):
            k = int(rng.integers(len(ps) - 2))
            trip = ps[k : k + 3]
            if sum(order[g].shape[1] for g in trip) > len(text):
                break
            pages, _ = r519.plant_pages(text, ps=trip, order=order, rng=rng)
            tasks.append((*tuple(pages[g] for g in trip), 1, 1))
            length.append(min(len(pages[g]) for g in trip))
        if not tasks:
            print(f"{style} {sect}: void", flush=True)
            continue
        z = zed(run(tasks), length=np.array(length), form=np.zeros(len(tasks), int), saved=saved)
        print(f"{style} {sect}: {int((z >= bar).sum())}/{len(tasks)}", z.round(1).tolist(), flush=True)


def main() -> None:
    """Run the STAGE env stage: nulls, controls, plants or real."""
    stage = os.environ["STAGE"]
    rng = np.random.default_rng(5270)
    c, lay = s1.unsolved()
    plan, order = d.scope_pages(lay), d.orders(lay)
    ctl = s1.english_controls(lay)["C1 uniform key, skip"]
    tests = len(triples(c, plan, order)[0])
    if stage == "nulls":
        stage_nulls(ctl, tests=tests, rng=rng)
        return
    saved = np.load(NULL)
    if stage == "real":
        b.rules_clean("527")
    if stage in ("real", "controls"):
        stage_score(c if stage == "real" else ctl, plan=plan, order=order, saved=saved)
        return
    stage_plants(os.environ["STYLE"], plan, order, saved, rng)


if __name__ == "__main__":
    main()
