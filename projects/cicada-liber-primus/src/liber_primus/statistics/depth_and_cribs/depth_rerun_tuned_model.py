"""Round #519: #518's three tests rerun under r519_style's tuned model, nulls rebuilt. Plants never reuse plaintext in
a section, so the solved text (2,058 runes) plants only three-page sections; slips adds a dropped, an inserted and a
misread rune per page. Stages: nulls (PART), merge, controls, plants (STYLE), slips, real.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.depth_and_cribs.depth_rerun_tuned_model
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.statistics.depth_and_cribs import depth_style_model as st
from liber_primus.statistics.depth_and_cribs import two_text_depth as p
from liber_primus.statistics.depth_and_cribs.two_text_depth import long_tasks as all_long_tasks
from liber_primus.statistics.page_reuse import page_restart_depth as d
from liber_primus.statistics.shared_machinery import page_alignment_battery as b

_store = np.load(st.STORE)
LM, BACK, BURTON = _store["lm"], _store["back"], _store["burton"]
NULL = b.OUT / "r519_null.npz"
PARTS = {"short-V": (0, 1), "short-B": (0, -1), "long-V": (1, 1), "long-B": (1, -1)}


def score(task: tuple) -> float:
    """Both texts cut to the shorter one's length, as the nulls are: a longer partner gives the beam room to gain."""
    a, b_, back, sign, band = task
    m = min(len(a), len(b_))
    return p.pair_score(
        a[:m], b_=b_[:m], lma=LM, lmb=BACK if back else LM, sign=sign, keep=p.KEEP, band=band, skip=p.SKIP
    )


def run(tasks: list[tuple]) -> np.ndarray:
    """Score the task tuples across the process pool and return the scores as an array."""
    with ProcessPoolExecutor(p.JOBS) as pool:
        return np.array(list(pool.map(score, tasks, chunksize=8)))


def long_forward(c: np.ndarray, sect: dict) -> tuple[list[tuple], np.ndarray, list[str]]:
    """#518's run-on tasks without the key-backward form, which no null here calibrates."""
    tasks, length, names = all_long_tasks(c, sect)
    keep = [i for i, n in enumerate(names) if "|fwd|" in n]
    return [tasks[i] for i in keep], length[keep], [names[i] for i in keep]


p.run = run  # ty: ignore[invalid-assignment]  # deliberate override of #518's scorer
# The key-backward form scores with the reversed model, and under a mixed sign it ran above every forward null.
p.PAIRS = tuple(f for f in p.PAIRS if not f[2])
p.long_tasks = long_forward  # ty: ignore[invalid-assignment]  # deliberate override, forward forms only


def stage_nulls(ctl: np.ndarray, *, part: str) -> None:
    """Score one PART of the null tasks and save the scores."""
    long_, sign = PARTS[part]
    grid, reps, band = (p.GRID_LONG, p.REPS_LONG, p.LONG) if long_ else (p.GRID_SHORT, p.REPS_SHORT, p.SHORT)
    tasks = [
        t
        for t in p.null_tasks(
            ctl, grid=grid, reps=reps, band=band, rng=np.random.default_rng(5195 + 2 * long_ + (sign < 0))
        )
        if t[3] == sign
    ]
    np.save(b.OUT / f"r519_null_{part}.npy", run(tasks))
    print(f"{part}: {len(tasks)} pairs done", flush=True)


def stage_merge(plan: dict) -> None:
    """Merge the null parts into per-length rates and save the section bars."""
    load = {k: np.load(b.OUT / f"r519_null_{k}.npy") for k in PARTS}
    short = np.concatenate([load["short-V"], load["short-B"]])
    long_ = np.concatenate([load["long-V"], load["long-B"]])
    mu, sd, pool = p.rate(short, p.GRID_SHORT, p.REPS_SHORT)
    mul, sdl, pool_l = p.rate(long_, p.GRID_LONG, p.REPS_LONG)
    table = p.section_bars(pool, plan=plan, rng=np.random.default_rng(5194))
    tmu, tsd = table.mean(axis=0), table.std(axis=0)
    bar = float(np.quantile(((table - tmu) / tsd).max(axis=1), 1 - p.ALPHA / p.GROUPS))
    np.savez(NULL, mu=mu, sd=sd, pool=pool, mul=mul, sdl=sdl, pool_l=pool_l, tmu=tmu, tsd=tsd, bar=bar)
    print("short mean by sign", mu.round(3).tolist(), "sd", sd.round(3).tolist())
    print("long mean by sign", mul.round(3).tolist(), "sd", sdl.round(3).tolist())
    print(f"section bar {bar:.2f}", "z tails", np.quantile(pool, [0.5, 0.99, 0.999]).round(2).tolist(), flush=True)


def plant_pages(text: np.ndarray, *, ps: list[int], order: dict, rng: np.random.Generator) -> tuple[dict, dict]:
    """One key restarting on each page, forward Vigenere; the pages hold one unbroken stretch of plaintext."""
    sizes = [order[g].shape[1] for g in ps]
    if sum(sizes) > len(text):
        raise SystemExit(f"plant text of {len(text)} runes cannot fill {sum(sizes)} without repeats")
    key, at = rng.integers(p.N, size=4000), int(rng.integers(len(text) - sum(sizes) + 1))
    pages, how = {}, {}
    for g, n in zip(ps, sizes, strict=True):
        pages[g], how[g] = p.enciphered(text[at : at + n], key=key[: 3 * n], sign=1), (0, 1, 0)
        at += n
    return pages, how


def slipped(page: np.ndarray, *, rng: np.random.Generator) -> np.ndarray:
    """One cipher rune dropped, one inserted and one misread, at random places."""
    out = np.delete(page, rng.integers(len(page)))
    out = np.insert(out, rng.integers(len(out)), rng.integers(p.N))
    k = rng.integers(len(out))
    out[k] = (out[k] + rng.integers(1, p.N)) % p.N
    return out


def stage_plants(plan: dict, order: dict, saved: dict, slips: bool) -> None:
    """Run the plants, or the dropped, inserted and misread slips, against the saved bars."""
    rng = np.random.default_rng(5197 if slips else 5196)
    texts = (
        {"novel": p.HELD} if slips else {"solved": p._solved[len(p._solved) // 2 :], "Burton": BURTON, "novel": p.HELD}
    )
    for style, text in texts.items():
        if os.environ.get("STYLE", style) != style:
            continue
        for j, (name, ps) in enumerate(plan.items()):
            if sum(order[g].shape[1] for g in ps) > len(text):
                print(f"{style} {name}: void, text too short", flush=True)
                continue
            zs = []
            for _ in range(p.PLANTS):
                pages, how = plant_pages(text, ps=ps, order=order, rng=rng)
                if slips:
                    pages = {g: slipped(v, rng=rng) for g, v in pages.items()}
                z = p.plant_stat(pages, how=how, ps=ps, mu=saved["mu"], sd=saved["sd"], pool=saved["pool"], rng=rng)
                zs.append((z - saved["tmu"][j]) / saved["tsd"][j])
            hits = sum(z >= float(saved["bar"]) for z in zs)
            tag = f"{style}{' with slips' if slips else ''} {name}"
            print(f"{tag} V form 0: {hits}/{p.PLANTS}", np.round(zs, 1).tolist(), flush=True)


def main() -> None:
    """Run the STAGE env stage: nulls, merge, controls, plants, slips or real."""
    stage = os.environ["STAGE"]
    c, lay = p.s1.unsolved()
    plan, order = d.scope_pages(lay), d.orders(lay)
    ctl = p.s1.english_controls(lay)["C1 uniform key, skip"]
    if stage == "nulls":
        stage_nulls(ctl, part=os.environ["PART"])
        return
    if stage == "merge":
        stage_merge(plan)
        return
    saved = dict(np.load(NULL))
    if stage in ("plants", "slips"):
        stage_plants(plan, order, saved, stage == "slips")
        return
    if stage == "real":
        b.rules_clean("519")
    p.stage_score(c if stage == "real" else ctl, plan=plan, order=order, saved=saved)


if __name__ == "__main__":
    main()
