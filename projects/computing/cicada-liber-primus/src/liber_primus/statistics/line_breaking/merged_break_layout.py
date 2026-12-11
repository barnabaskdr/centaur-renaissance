"""Round #337: the solved pages' between-word line breaks merged at the rate that gives them the unsolved in-word share
(#330), and the spanning-minus-within word length set against the unsolved and unmerged values, line bootstrap.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_breaking.merged_break_layout
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback.running_sum_totient_key import TEXTS
from liber_primus.statistics.line_breaking.break_share_prediction import BREAKS, REPS, lines, x


def parse(i: int) -> list[dict]:
    """Parse a segment into lines with their words and break flags."""
    text = TEXTS[i].replace("\n", "")
    cur: dict = {"w": [], "bw": False, "prev": 0}
    out, n, spans, home, last = [cur], 0, False, cur, 0
    for j, ch in enumerate(text):
        if ch in lp.IDX:
            if not n:
                home = cur
            n += 1
        elif ch in BREAKS:
            after = text[j + 1 :].lstrip(BREAKS)[:1]
            rune_after = bool(after) and after in lp.IDX
            spans |= bool(n) and rune_after
            cur = {"w": [], "bw": not n and rune_after, "prev": last}
            out.append(cur)
        elif n:
            home["w"].append((n, spans))
            last, n, spans = n, 0, False
    if n:
        home["w"].append((n, spans))
    return out


def e(ls: list[dict], f: float, rng: np.random.Generator) -> float:
    """Return the spanning-minus-within word length at a merge rate."""
    sp, wi = [], []
    for ln in ls:
        ws = ln["w"]
        if ln["bw"] and ws and f and rng.random() < f:
            sp.append(ln["prev"] + ws[0][0])
            ws = ws[1:]
        for n, s in ws:
            (sp if s else wi).append(n)
    return float(np.mean(sp) - np.mean(wi))


def main() -> None:
    """Merge the solved breaks at the rate that matches the unsolved in-word share."""
    rng = np.random.default_rng(337)
    un = [ln for i in lp.UNSOLVED for ln in parse(i=i)]
    so = [ln for i in lp.SOLVED_PLAIN for ln in parse(i=i)]
    cu = np.array([ln for i in lp.UNSOLVED for ln in lines(i=i)])
    cs = np.array([ln for i in lp.SOLVED_PLAIN for ln in lines(i=i)])
    t = cs.sum(axis=0)
    f = min(1.0, (x(cu) - x(cs)) / (t[2] * (1 / t[0] - 1 / t[3])))
    eu, es, em = e(ls=un, f=0, rng=rng), e(ls=so, f=0, rng=rng), np.mean([e(ls=so, f=f, rng=rng) for _ in range(200)])
    t1, t2, gap = [], [], []
    for _ in range(REPS):
        bu = [un[j] for j in rng.integers(0, len(un), len(un))]
        bs = [so[j] for j in rng.integers(0, len(so), len(so))]
        a, b, m = e(ls=bu, f=0, rng=rng), e(ls=bs, f=0, rng=rng), e(ls=bs, f=f, rng=rng)
        t1.append(a - b)
        t2.append(a - m)
        gap.append(m - b)
    q1, q2 = np.quantile(t1, [0.005, 0.995]), np.quantile(t2, [0.005, 0.995])
    nbw = sum(ln["bw"] for ln in so)
    print(
        f"python {sys.version.split()[0]}; merge rate f {f:.3f} of {t[2]} solved between-word breaks "
        f"({nbw} line-initial)"
    )
    print(f"   E unsolved {eu:.3f}; E solved {es:.3f}; E solved merged {em:.3f}; median gap {np.median(gap):.3f}")
    print(f"   T1 {eu - es:.3f} (99% {q1[0]:.3f} to {q1[1]:.3f}); T2 {eu - em:.3f} (99% {q2[0]:.3f} to {q2[1]:.3f})")
    merges = q1[0] > 0 and q2[0] <= 0 <= q2[1]
    layout = q2[1] < 0 and q1[0] <= 0 <= q1[1]
    print(f"#337 merges favoured {merges}; layout favoured {layout}; no decision {not (merges or layout)}")


if __name__ == "__main__":
    main()
