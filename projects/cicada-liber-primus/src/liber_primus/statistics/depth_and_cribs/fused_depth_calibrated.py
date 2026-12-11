"""Round #533's second fused branch: #533's fused model with #519's two calibration changes (pairs cut to the shorter
page, key-backward forms dropped); folds, read through the reversed model, are standardised on their own nulls.
#533's forward nulls are reused. Stages: foldnulls (one PART per call), merge, controls, plants, real.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.depth_and_cribs.fused_depth_calibrated
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.statistics.depth_and_cribs import fused_depth_test as f
from liber_primus.statistics.depth_and_cribs import two_text_depth as p
from liber_primus.statistics.page_reuse import page_restart_depth as d

NULL = p.b.OUT / "r533b_null.npz"
# (long, neg): a fold negates both halves for its Beaufort reading, so each negation gets its own null.
FOLD_PARTS = {"short-V": (0, 1), "short-B": (0, -1), "long-V": (1, 1), "long-B": (1, -1)}
_all_long_tasks = p.long_tasks


def score(task: tuple) -> float:
    """Both texts cut to the shorter one's length, as the nulls are: a longer partner gives the beam room to gain."""
    a, b_, back, sign, band = task
    m = min(len(a), len(b_))
    return p.pair_score(
        a[:m], b_=b_[:m], lma=f.LM, lmb=f.BACK if back else f.LM, sign=sign, keep=p.KEEP, band=band, skip=p.SKIP
    )


def run(tasks: list[tuple]) -> np.ndarray:
    """Score the task tuples across the process pool and return the scores as an array."""
    with ProcessPoolExecutor(p.JOBS) as pool:
        return np.array(list(pool.map(score, tasks, chunksize=8)))


def long_forward(c: np.ndarray, sect: dict) -> tuple[list[tuple], np.ndarray, list[str]]:
    """Keep only the forward long-page tasks with their lengths and names."""
    tasks, length, names = _all_long_tasks(c, sect)
    keep = [i for i, n in enumerate(names) if "|fwd|" in n]
    return [tasks[i] for i in keep], length[keep], [names[i] for i in keep]


p.run = run  # ty: ignore[invalid-assignment]  # deliberate override: the fused model, pairs cut to the shorter text
p.PAIRS = tuple(form for form in p.PAIRS if not form[2])
p.long_tasks = long_forward  # ty: ignore[invalid-assignment]  # deliberate override, forward forms only


def stage_foldnulls(ctl: np.ndarray, *, part: str) -> None:
    """Pairs from the stream's two halves, the second read backward through the reversed model, as a fold is."""
    long_, neg = FOLD_PARTS[part]
    grid, reps, band = (p.GRID_LONG, p.REPS_LONG, p.LONG) if long_ else (p.GRID_SHORT, p.REPS_SHORT, p.SHORT)
    rng, half, tasks = np.random.default_rng(5336 + 2 * long_ + (neg < 0)), len(ctl) // 2, []
    for length in grid:
        for _ in range(reps):
            i, j = int(rng.integers(half - length)), half + int(rng.integers(len(ctl) - half - length))
            x, y = ctl[i : i + length], ctl[j : j + length][::-1]
            tasks.append(((neg * x) % p.N, (neg * y) % p.N, 1, 1, band))
    np.save(p.b.OUT / f"r533b_fold_{part}.npy", run(tasks))
    print(f"fold {part}: {len(tasks)} pairs done", flush=True)


def stage_merge(plan: dict) -> None:
    """Merge the forward and fold null parts into rates and section bars."""
    load = {k: np.load(p.b.OUT / f"r533_null_{k}.npy") for k in f.PARTS}
    fold = {k: np.load(p.b.OUT / f"r533b_fold_{k}.npy") for k in FOLD_PARTS}
    mu, sd, pool = p.rate(np.concatenate([load["short-V"], load["short-B"]]), p.GRID_SHORT, p.REPS_SHORT)
    mul, sdl, pool_l = p.rate(np.concatenate([load["long-V"], load["long-B"]]), p.GRID_LONG, p.REPS_LONG)
    fmu, fsd, fpool = p.rate(np.concatenate([fold["short-V"], fold["short-B"]]), p.GRID_SHORT, p.REPS_SHORT)
    fmul, fsdl, fpool_l = p.rate(np.concatenate([fold["long-V"], fold["long-B"]]), p.GRID_LONG, p.REPS_LONG)
    table = p.section_bars(pool, plan=plan, rng=np.random.default_rng(5334))
    tmu, tsd = table.mean(axis=0), table.std(axis=0)
    bar = float(np.quantile(((table - tmu) / tsd).max(axis=1), 1 - p.ALPHA / p.GROUPS))
    np.savez(
        NULL,
        mu=mu,
        sd=sd,
        pool=pool,
        mul=mul,
        sdl=sdl,
        pool_l=pool_l,
        tmu=tmu,
        tsd=tsd,
        bar=bar,
        fmu=fmu,
        fsd=fsd,
        fpool=fpool,
        fmul=fmul,
        fsdl=fsdl,
        fpool_l=fpool_l,
    )
    print("fold short mean by neg", fmu.round(3).tolist(), "against forward", mu.round(3).tolist())
    print("fold long mean by neg", fmul.round(3).tolist(), "against forward", mul.round(3).tolist())
    print(f"section bar {bar:.2f}", "z tails", np.quantile(pool, [0.5, 0.99, 0.999]).round(2).tolist(), flush=True)


def fold_z(tasks: list[tuple], *, length: np.ndarray, grid: tuple, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """fold_tasks alternates the two negations, which zed's sign row stands in for here."""
    return p.zed(run(tasks), length=length, sign=np.tile([1, -1], len(tasks) // 2), grid=grid, mu=mu, sd=sd)


def stage_score(c: np.ndarray, *, plan: dict, order: dict, saved: dict) -> None:
    """#518's stage_score, with the folds read against the fold nulls."""
    pairs = p.section_pairs(plan)
    tasks, length = p.pair_tasks(c, order=order, pairs=pairs)
    z = p.zed(run(tasks), length=length, sign=p.signs(tasks), grid=p.GRID_SHORT, mu=saved["mu"], sd=saved["sd"])
    print(f"all pair z: mean {z.mean():.3f}, sd {z.std():.3f}, largest {z.max():.2f}", flush=True)
    stat = p.section_stat(z, pairs=pairs, plan=plan)
    std = (np.array(list(stat.values())) - saved["tmu"]) / saved["tsd"]
    print(f"P1 bar {float(saved['bar']):.2f}", dict(zip(plan, std.round(2).tolist(), strict=True)), flush=True)
    pages, sect = p.spans(order, plan)
    t, n, names = p.fold_tasks(c, spans=pages, band=p.SHORT)
    zf = fold_z(t, length=n, grid=p.GRID_SHORT, mu=saved["fmu"], sd=saved["fsd"])
    t, n, names_s = p.fold_tasks(c, spans=sect, band=p.LONG)
    zs = fold_z(t, length=n, grid=p.GRID_LONG, mu=saved["fmul"], sd=saved["fsdl"])
    p.page_folds(zf, names=np.array(names), plan=plan, pool=saved["fpool"])
    bar = p.tail_bar(saved["fpool_l"], tests=len(zs), level=p.ALPHA / p.GROUPS / 2)
    print(
        f"P2 section folds bar {bar:.2f}",
        dict(zip(names_s[::2], zs.reshape(-1, 2).max(axis=1).round(2).tolist(), strict=True)),
        flush=True,
    )
    t, n, names_l = p.long_tasks(c, sect)
    zl = p.zed(run(t), length=n, sign=p.signs(t), grid=p.GRID_LONG, mu=saved["mul"], sd=saved["sdl"])
    top = np.argsort(-zl)[:5]
    bar = p.tail_bar(saved["pool_l"], tests=len(zl), level=p.ALPHA / p.GROUPS)
    print(
        f"P3 bar {bar:.2f}, mean z {zl.mean():.3f}, sd {zl.std():.3f}",
        [(names_l[i], round(float(zl[i]), 2)) for i in top],
        flush=True,
    )


def main() -> None:
    """Run the STAGE env stage: foldnulls, merge, controls, plants or real."""
    stage = os.environ["STAGE"]
    c, lay = p.s1.unsolved()
    plan, order = d.scope_pages(lay), d.orders(lay)
    ctl = p.s1.english_controls(lay)["C1 uniform key, skip"]
    if stage == "foldnulls":
        stage_foldnulls(ctl, part=os.environ["PART"])
        return
    if stage == "merge":
        stage_merge(plan)
        return
    saved = dict(np.load(NULL))
    if stage == "plants":
        flat = f.fused_flat()
        p.HELD = flat[len(flat) // 2 :]
        p.stage_plants("novel", plan, order, saved, np.random.default_rng(5180))
        return
    if stage == "real":
        p.b.rules_clean("533")
    stage_score(c if stage == "real" else ctl, plan=plan, order=order, saved=saved)


if __name__ == "__main__":
    main()
