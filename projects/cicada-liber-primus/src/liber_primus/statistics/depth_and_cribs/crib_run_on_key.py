"""Round #528: #521's cribs under a key that restarts per section and runs on through its pages. A crib at offset t
fixes the key there, so every other section's plaintext at t, give or take skip drift (the band). The null scores
the same partners far from t. Stages: nulls, controls, plants (one STYLE per call), real.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.depth_and_cribs.crib_run_on_key
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.statistics.depth_and_cribs import crib_placement as r521
from liber_primus.statistics.depth_and_cribs import depth_rerun_tuned_model as r519
from liber_primus.statistics.depth_and_cribs import two_text_depth as p
from liber_primus.statistics.page_reuse import page_restart_depth as d
from liber_primus.statistics.shared_machinery import page_alignment_battery as b

N, OFFS, PLANTS, PLANT_RUNES, ALPHA = p.N, 8, 10, (10, 16, 24), 0.005
# Would-be doublets skip at about 2.8% of runes, so two sections' drift at offset t has sd near sqrt(0.056 t).
DRIFT = 0.056
NULL = b.OUT / "r528_null.npz"


def band_at(t: int) -> int:
    """Return the skip-drift band for a crib at section offset t, capped at 40."""
    return min(40, 8 + int(3 * np.sqrt(DRIFT * t)))


def score(task: tuple) -> float:
    """Score one crib against one partner section at its offset, within the drift band."""
    crib, a, seg, sign, base, band = task
    return r521.crib_score(crib, a=a, b_=seg, base=base, lmb=r519.LM, sign=sign, band=band, skip=p.SKIP)


def run(tasks: list[tuple]) -> np.ndarray:
    """Score the task tuples across the process pool and return the scores as an array."""
    with ProcessPoolExecutor(p.JOBS) as pool:
        return np.array(list(pool.map(score, tasks, chunksize=16)))


def window(x: np.ndarray, t: int, n: int, band: int) -> tuple[np.ndarray, int]:
    """Cut the partner stretch around offset t, padded by the band, and return it with the crib start."""
    lo = max(0, t - band)
    return x[lo : t + n + band], t - lo


def sections(c: np.ndarray, *, lay) -> tuple[dict, dict]:
    """Each section's cipher in forward order, and each page's (section, offset within it)."""
    plan, order = d.scope_pages(lay), d.orders(lay)
    sect, start = {}, {}
    for name, ps in plan.items():
        at = 0
        for g in ps:
            start[g] = (name, at)
            at += order[g].shape[1]
        sect[name] = np.concatenate([c[order[g][0]] for g in ps])
    return sect, start


def partner_tasks(crib, *, a, t, home, sect, rng, offs):
    """Real and null tasks for one crib at section offset t, as (task, key) lists; key is (partner, sign index)."""
    band, real, null = band_at(t), [], []
    for other, x in sect.items():
        if other == home or len(x) < t + len(crib):
            continue
        far = [u for u in range(len(x) - len(crib)) if abs(u - t) > 4 * band]
        if len(far) < offs:
            continue
        seg, base = window(x, t, len(crib), band)
        picks = rng.choice(far, offs, replace=False)
        for sg, (neg, sign) in enumerate(r521.SIGNS):
            real.append(((crib, (neg * a) % N, (neg * seg) % N, sign, base, band), (other, sg)))
            for u in picks:
                sn, bn = window(x, int(u), len(crib), band)
                null.append(((crib, (neg * a) % N, (neg * sn) % N, sign, bn, band), (other, sg)))
    return real, null


def design(c: np.ndarray, *, lay, rng: np.random.Generator) -> tuple[list, list, list, list, list]:
    """Placements by LP2's word lengths; owners are (placement, partner, sign index)."""
    order = d.orders(lay)
    sect, start = sections(c, lay=lay)
    cribs = r521.crib_list()
    pw = r521.page_words(lay, order=order)
    places = r521.placements(cribs, pw={g: v for g, v in pw.items() if g in start})
    t_, owner, tn, owner_n = [], [], [], []
    for pi, (name, g, at) in enumerate(places):
        crib = np.array([r for w in cribs[name] for r in w], dtype=np.int64)
        home, off = start[g]
        t = off + at
        real, null = partner_tasks(crib, a=sect[home][t : t + len(crib)], t=t, home=home, sect=sect, rng=rng, offs=OFFS)
        t_ += [x for x, _ in real]
        owner += [(pi, *k) for _, k in real]
        tn += [x for x, _ in null]
        owner_n += [(pi, *k) for _, k in null]
    print(f"placements {len(places)}, partner tasks {len(t_)}, null tasks {len(tn)}", flush=True)
    return places, t_, owner, tn, owner_n


def zed(values: np.ndarray, *, owner: list, null: np.ndarray, owner_n: list) -> tuple[np.ndarray, np.ndarray]:
    """z per (placement, sign) against that placement's own far-offset draws, for real and null alike."""
    kr = np.array([o[0] * 4 + o[2] for o in owner])
    kn = np.array([o[0] * 4 + o[2] for o in owner_n])
    zr, zn = np.empty(len(values)), np.empty(len(null))
    for k in np.unique(kn):
        ref = null[kn == k]
        mu, sd = ref.mean(), ref.std()
        zr[kr == k], zn[kn == k] = (values[kr == k] - mu) / sd, (ref - mu) / sd
    return zr, zn


def stat(z: np.ndarray, owner: list) -> dict[tuple[int, int], float]:
    """Sum the z of each page and sign group, scaled by the square root of its count."""
    acc: dict[tuple[int, int], list[float]] = {}
    for v, (pi, _, sg) in zip(z, owner, strict=True):
        acc.setdefault((pi, sg), []).append(float(v))
    return {k: float(np.sum(v) / np.sqrt(len(v))) for k, v in acc.items()}


def bar(zn, owner_n: list, owner: list, rng: np.random.Generator, reps: int = 2000, pool_all: bool = False) -> float:
    """99.5% point of the largest placement statistic with each placement's partners drawn from null z."""
    pools: dict[tuple[int, int], list[float]] = {}
    for v, (pi, _, sg) in zip(zn, owner_n, strict=True):
        pools.setdefault((0, 0) if pool_all else (pi, sg), []).append(float(v))
    sizes: dict[tuple[int, int], int] = {}
    for pi, _, sg in owner:
        sizes[(pi, sg)] = sizes.get((pi, sg), 0) + 1
    top = np.full(reps, -np.inf)
    for k, h in sizes.items():
        ref = np.array(pools[(0, 0) if pool_all else k])
        top = np.maximum(top, rng.choice(ref, (reps, h)).sum(axis=1) / np.sqrt(h))
    return float(np.quantile(top, 1 - ALPHA))


def stage_score(c: np.ndarray, *, lay, save: bool, fixed: float | None = None) -> None:
    """Score real or control cribs against the offset-shifted nulls and save the bar."""
    rng = np.random.default_rng(5280)
    places, t_, owner, tn, owner_n = design(c, lay=lay, rng=rng)
    null = run(tn)
    real = run(t_)
    zr, zn = zed(real, owner=owner, null=null, owner_n=owner_n)
    level = bar(zn, owner_n, owner, rng)
    if save:
        # Own-offset control partners spread wider (sd above 1) than self-standardised far draws.
        level = bar(zr, owner, owner, rng, pool_all=True)
        np.savez(NULL, bar=level, ctl=zr)
    level = level if fixed is None else fixed
    s = stat(zr, owner)
    top = sorted(s.items(), key=lambda kv: -kv[1])[:6]
    names = ("VV", "BB", "VB", "BV")
    print(f"bar {level:.2f}; partner z mean {zr.mean():.3f}, sd {zr.std():.3f}, largest {zr.max():.2f}")
    print("top placements:", [(places[pi], names[sg], round(v, 2)) for (pi, sg), v in top], flush=True)


def stage_plants(lay, style: str, level: float) -> None:
    """A key restarting on each section and running on; the crib is the true plaintext at a random section offset."""
    rng = np.random.default_rng(5281)
    order, plan = d.orders(lay), d.scope_pages(lay)
    sizes = {name: sum(order[g].shape[1] for g in ps) for name, ps in plan.items()}
    text = {"novel": p.HELD, "Burton": r519.BURTON}[style]
    tasks, tag = [], []
    for n in PLANT_RUNES:
        for home in plan:
            for k in range(PLANTS):
                key = rng.integers(N, size=3 * max(sizes.values()))
                sect, plain, at = {}, {}, int(rng.integers(len(text) - sum(sizes.values())))
                for name, m in sizes.items():
                    plain[name] = text[at : at + m]
                    sect[name] = p.enciphered(plain[name], key=key[: 3 * m], sign=1)
                    at += m
                t = int(rng.integers(sizes[home] - n))
                crib = plain[home][t : t + n].astype(np.int64)
                real, null = partner_tasks(crib, a=sect[home][t : t + n], t=t, home=home, sect=sect, rng=rng, offs=OFFS)
                for x, (other, sg) in real:
                    if sg == 0:
                        tasks.append(x)
                        tag.append((n, home, k, other, 1))
                for x, (other, sg) in null:
                    if sg == 0:
                        tasks.append(x)
                        tag.append((n, home, k, other, 0))
    values = run(tasks)
    for n in PLANT_RUNES:
        for home in plan:
            zs = []
            for k in range(PLANTS):
                rows = [i for i, g in enumerate(tag) if g[:3] == (n, home, k)]
                vr = np.array([values[i] for i in rows if tag[i][4]])
                vn = np.array([values[i] for i in rows if not tag[i][4]])
                if len(vr):
                    zs.append(float(((vr - vn.mean()) / vn.std()).sum() / np.sqrt(len(vr))))
            hits = sum(z >= level for z in zs)
            print(f"{style} crib {n} in {home}: {hits}/{len(zs)}", np.round(zs, 1).tolist(), flush=True)


def main() -> None:
    """Run the STAGE env stage: nulls, controls, plants or real."""
    stage = os.environ["STAGE"]
    c, lay = p.s1.unsolved()
    if stage == "controls":
        stage_score(p.s1.english_controls(lay)["C1 uniform key, skip"], lay=lay, save=True)
        return
    if stage == "nulls":
        rng = np.random.default_rng(5280)
        _places, _, owner, tn, owner_n = design(c, lay=lay, rng=rng)
        null = run(tn)
        _, zn = zed(np.zeros(0), owner=[], null=null, owner_n=owner_n)
        level = bar(zn, owner_n, owner, rng)
        np.savez(NULL, bar=level)
        print(f"bar {level:.2f}; null z tails {np.quantile(zn, [0.5, 0.99, 0.999]).round(2).tolist()}", flush=True)
        return
    level = float(np.load(NULL)["bar"])
    if stage == "plants":
        stage_plants(lay, os.environ["STYLE"], level)
        return
    if stage == "real":
        b.rules_clean("528")
        stage_score(c, lay=lay, save=False, fixed=level)


if __name__ == "__main__":
    main()
