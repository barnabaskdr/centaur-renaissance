"""Round #532: is #520's Burton fit a style, or #423's fused function words? Burton, prose fused by #423's two smallest
fitting forms, random-token fusion and #070's partial removal each get #520's word-length chain and exclusion z,
from Pride and Prejudice; Emerson's Essays is held out. Stages: screen, real.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_insertion_nulls.fused_style_fit
"""

import os
from statistics import NormalDist

import numpy as np

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.statistics.language_word_lengths import language_length_atlas as r520
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean
from liber_primus.statistics.word_length_english.function_word_removal import FUNCTION
from liber_primus.statistics.word_shape_texts.equal_sum_word_swap import tokens

FORMS = {"fused THE OF": frozenset({"THE", "OF"}), "fused THE AND OF HE": frozenset({"THE", "AND", "OF", "HE"})}
RANDOM, TRIMS, BASE, HOLD = 0.25, tuple(round(0.1 * k, 1) for k in range(1, 10)), "pg1342", "pg2944"
MODELS = 1 + len(FORMS) + 1 + len(TRIMS)
BAR = -NormalDist().inv_cdf(0.005 / MODELS)


def prose(name: str) -> tuple[list[str], list[bool]]:
    """Return the tokens and first-word flags of a prose text."""
    return tokens(e6.body(f"{name}.txt"))


def fuse_text(
    words: list[str], *, first: list[bool], picks: frozenset[str] | None, rate: float, rng: np.random.Generator
) -> list[list[int]]:
    """Rune words with picked words (any if picks is None) written as one rune prefixed to the next word in the unit."""
    out: list[list[int]] = []
    carry: list[int] = []
    for n, w in enumerate(words):
        r = runes(w)
        if not r:
            continue
        nxt_in_unit = n + 1 < len(words) and not first[n + 1]
        if nxt_in_unit and (picks is None or w in picks) and rng.random() < rate:
            carry += r[:1]
            continue
        out.append(carry + r)
        carry = []
    return out


def trimmed(words: list[str], *, f: float, rng: np.random.Generator) -> list[int]:
    """Return word lengths with function words removed at rate f."""
    return [len(r) for w in words if not (w in FUNCTION and rng.random() < f) if (r := runes(w))]


def accounts(rng: np.random.Generator) -> dict[str, list[int]]:
    """Each account's word lengths; one homogeneous text each, since a pooled text's blocks spread too widely."""
    texts = [prose(BASE)]
    out = {"Burton (as written)": r520.held(*r520.HELD["Early modern English (Burton)"])}
    for k, picks in FORMS.items():
        out[k] = [len(w) for ws, fs in texts for w in fuse_text(ws, first=fs, picks=picks, rate=1.0, rng=rng)]
    out[f"random tokens fused at {RANDOM}"] = [
        len(w) for ws, fs in texts for w in fuse_text(ws, first=fs, picks=None, rate=RANDOM, rng=rng)
    ]
    for f in TRIMS:
        out[f"function words removed at {f}"] = [x for ws, _ in texts for x in trimmed(ws, f=f, rng=rng)]
    if len(out) != MODELS:
        raise SystemExit(f"{len(out)} models against {MODELS}")
    return out


def stage_screen(acc: dict[str, list[int]], rng: np.random.Generator) -> None:
    """Build the control accounts and screen the fused forms."""
    ws, fs = prose(HOLD)
    size, mid = len(r520.lp2()), len(ws) // 2
    blocks = {"Essays as written": [len(r) for w in ws[mid : mid + size] if (r := runes(w))]}
    for k, picks in FORMS.items():
        blocks[f"Essays {k}"] = [len(w) for w in fuse_text(ws[mid:], first=fs[mid:], picks=picks, rate=1.0, rng=rng)][
            :size
        ]
    blocks["solved pages"] = list(r520.solved() + 1)
    for name, lengths in blocks.items():
        z = r520.exclusion(r520.classes(lengths), texts=acc)
        print(f"control, {name} ({len(lengths)} words): excluded {[k for k, v in z.items() if v < -BAR]}", flush=True)
        print(f"   z {z}", flush=True)


def stage_real(acc: dict[str, list[int]]) -> None:
    """Score LP2 against the accounts with the exclusion z."""
    rules_clean("532")
    c = r520.lp2()
    z = r520.exclusion(c, texts=acc)
    fits = [k for k, v in z.items() if v >= -BAR]
    print(f"LP2 ({len(c)} words): fits {fits}; all z {z}", flush=True)
    models = {k: r520.chain(acc[k]) for k in acc}
    print("ranking:", [(k, round(v, 3)) for k, v in r520.ranking(c, models=models)], flush=True)
    print(
        "bootstrap share first, top five:",
        r520.boot_ranks(c, models=models, rng=np.random.default_rng(5321)),
        flush=True,
    )


def main() -> None:
    """Run the STAGE env stage: screen or real."""
    rng = np.random.default_rng(5320)
    acc = accounts(rng)
    print({k: len(v) for k, v in acc.items()}, flush=True)
    {"screen": lambda: stage_screen(acc, rng), "real": lambda: stage_real(acc)}[os.environ["STAGE"]]()


if __name__ == "__main__":
    main()
