"""Round #533: would #518's depth test, the one that ran a real stage, see a fused plaintext? #518's novel plants rerun
with THE, AND, OF and HE fused under the same draws; short of the bar, the test is rebuilt on a model trained on the
fused novel. Stages: repro, fused, train, nulls (one PART per call), merge, controls, plants, real.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.depth_and_cribs.fused_depth_test
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.statistics.depth_and_cribs import two_text_depth as p
from liber_primus.statistics.page_reuse import page_restart_depth as d
from liber_primus.statistics.word_insertion_nulls import fused_style_fit as f
from liber_primus.statistics.word_shape_texts.equal_sum_word_swap import tokens

FORM = "fused THE AND OF HE"
STORE, NULL = p.b.OUT / "r533_lm.npz", p.b.OUT / "r533_null.npz"
PARTS = {"short-V": (0, 1), "short-B": (0, -1), "long-V": (1, 1), "long-B": (1, -1)}
_store = np.load(STORE) if STORE.exists() else None
LM, BACK = (_store["lm"], _store["back"]) if _store is not None else (None, None)


def fused_flat() -> np.ndarray:
    """Fuse THE, AND, OF and HE in the novel and return its runes as one array."""
    words, first = tokens(e6.body("pg1342.txt"))
    fused = f.fuse_text(words, first=first, picks=f.FORMS[FORM], rate=1.0, rng=np.random.default_rng(0))
    return np.array([r for w in fused for r in w], dtype=np.int64)


def score(task: tuple) -> float:
    """Score one page pair under the fused model, forward or backward."""
    a, b_, back, sign, band = task
    return p.pair_score(a, b_=b_, lma=LM, lmb=BACK if back else LM, sign=sign, keep=p.KEEP, band=band, skip=p.SKIP)


def run(tasks: list[tuple]) -> np.ndarray:
    """Score the task tuples across the process pool and return the scores as an array."""
    with ProcessPoolExecutor(p.JOBS) as pool:
        return np.array(list(pool.map(score, tasks, chunksize=8)))


def stage_train() -> None:
    """Train the forward and backward fused models on the fused novel plus the solved text."""
    flat = fused_flat()
    corpus = np.concatenate([flat[: len(flat) // 2], *[p.FIT] * 40])
    np.savez(STORE, lm=p.language(corpus), back=p.language(corpus[::-1]))
    print(f"fused novel {len(flat)} runes; model trained on {len(corpus)}", flush=True)


def stage_nulls(ctl: np.ndarray, *, part: str) -> None:
    """Score one PART of the null tasks and save the scores."""
    long_, sign = PARTS[part]
    grid, reps, band = (p.GRID_LONG, p.REPS_LONG, p.LONG) if long_ else (p.GRID_SHORT, p.REPS_SHORT, p.SHORT)
    rng = np.random.default_rng(5330 + 2 * long_ + (sign < 0))
    tasks = [t for t in p.null_tasks(ctl, grid=grid, reps=reps, band=band, rng=rng) if t[3] == sign]
    np.save(p.b.OUT / f"r533_null_{part}.npy", run(tasks))
    print(f"{part}: {len(tasks)} pairs done", flush=True)


def stage_merge(plan: dict) -> None:
    """Merge the null parts into per-length rates and section bars."""
    load = {k: np.load(p.b.OUT / f"r533_null_{k}.npy") for k in PARTS}
    mu, sd, pool = p.rate(np.concatenate([load["short-V"], load["short-B"]]), p.GRID_SHORT, p.REPS_SHORT)
    mul, sdl, pool_l = p.rate(np.concatenate([load["long-V"], load["long-B"]]), p.GRID_LONG, p.REPS_LONG)
    table = p.section_bars(pool, plan=plan, rng=np.random.default_rng(5334))
    tmu, tsd = table.mean(axis=0), table.std(axis=0)
    bar = float(np.quantile(((table - tmu) / tsd).max(axis=1), 1 - p.ALPHA / p.GROUPS))
    np.savez(NULL, mu=mu, sd=sd, pool=pool, mul=mul, sdl=sdl, pool_l=pool_l, tmu=tmu, tsd=tsd, bar=bar)
    print("short mean by sign", mu.round(3).tolist(), "sd", sd.round(3).tolist())
    print("long mean by sign", mul.round(3).tolist(), "sd", sdl.round(3).tolist())
    print(f"section bar {bar:.2f}", "z tails", np.quantile(pool, [0.5, 0.99, 0.999]).round(2).tolist(), flush=True)


def main() -> None:
    """Run the STAGE env stage: repro, fused, train, nulls, merge, controls, plants or real."""
    stage = os.environ["STAGE"]
    c, lay = p.s1.unsolved()
    plan, order = d.scope_pages(lay), d.orders(lay)
    ctl = p.s1.english_controls(lay)["C1 uniform key, skip"]
    if stage == "train":
        stage_train()
        return
    if stage in ("repro", "fused"):
        if stage == "fused":
            flat = fused_flat()
            p.HELD = flat[len(flat) // 2 :]
            print(f"fused held half: {len(p.HELD)} runes", flush=True)
        p.stage_plants("novel", plan, order, np.load(p.b.OUT / "r518_null.npz"), np.random.default_rng(5180))
        return
    p.run = run  # ty: ignore[invalid-assignment]  # deliberate override: #518's tests under the fused-trained model
    if stage == "nulls":
        stage_nulls(ctl, part=os.environ["PART"])
        return
    if stage == "merge":
        stage_merge(plan)
        return
    saved = dict(np.load(NULL))
    if stage == "plants":
        flat = fused_flat()
        p.HELD = flat[len(flat) // 2 :]
        p.stage_plants("novel", plan, order, saved, np.random.default_rng(5180))
        return
    if stage == "real":
        p.b.rules_clean("533")
    p.stage_score(c if stage == "real" else ctl, plan=plan, order=order, saved=saved)


if __name__ == "__main__":
    main()
