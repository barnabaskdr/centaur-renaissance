"""Round #538: does an English and Latin (or Old English) interleave by line or sentence fit LP2's word lengths? Each
mixture gets #520's chain and exclusion z; controls are Emerson as written and Emerson mixed with Caesar's last
quarter. Stages: screen, real (needs the rules).
Usage: lab.py run cicada-liber-primus liber_primus.statistics.language_word_lengths.bilingual_interleave
"""

import os
from statistics import NormalDist

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.bounds.additive_keys.rarest_step_bound import english
from liber_primus.statistics.language_word_lengths import language_length_atlas as r520
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean
from liber_primus.statistics.word_insertion_nulls import fused_style_fit as r532

OTHER = {"Latin": r520.HELD["Latin (Caesar)"], "Old English": r520.HELD["Old English (Beowulf)"]}
GRAINS, SHARES = (10, 20), (0.25, 0.5, 0.75)
ROUND: str = "538"
BAR = -NormalDist().inv_cdf(0.005 / (len(OTHER) * len(GRAINS) * len(SHARES)))


def interleave(a: list[int], *, b: list[int], grain: int, share: float) -> list[int]:
    """Blocks of grain words; of every four blocks, round(4 * share) come from b."""
    pattern = [k < round(4 * share) for k in range(4)]
    out, i, j, k = [], 0, 0, 0
    while i + grain <= len(a) and j + grain <= len(b):
        if pattern[k % 4]:
            out += b[j : j + grain]
            j += grain
        else:
            out += a[i : i + grain]
            i += grain
        k += 1
    return out


def accounts() -> tuple[dict[str, list[int]], list[int], list[int]]:
    """Return the English and mixture word lengths with the essay and Latin tail streams."""
    eng = [len(w) for w in english()]
    out, tails = {}, {}
    for lang, src in OTHER.items():
        other = r520.held(*src)
        cut = 3 * len(other) // 4
        tails[lang] = other[cut:]
        for g in GRAINS:
            for s in SHARES:
                out[f"{lang} B{g} s{s}"] = interleave(eng, b=other[:cut], grain=g, share=s)
    ws, _ = r532.prose(r532.HOLD)
    essays = [len(r) for w in ws if (r := runes(w))]
    return out, essays, tails["Latin"]


def main() -> None:
    """Run the STAGE env stage: screen or real."""
    acc, essays, latin_tail = accounts()
    size = len(r520.lp2())
    mid = len(essays) // 2
    plain = r520.classes(essays[mid : mid + size])
    mixed = r520.classes(interleave(essays[mid:], b=latin_tail, grain=20, share=0.5)[:size])
    zp, zm = r520.exclusion(plain, texts=acc), r520.exclusion(mixed, texts=acc)
    print(f"bar {BAR:.2f}; models {[(k, len(v)) for k, v in acc.items()]}", flush=True)
    print("control Essays as written:", zp, flush=True)
    print("control Essays + Caesar B20 s0.5:", zm, flush=True)
    sep = all(any(zp[f"{lang} B{g} s{s}"] < -BAR for g in GRAINS for s in (0.5, 0.75)) for lang in OTHER)
    own = zm["Latin B20 s0.5"] >= -BAR
    print(f"gate: plain English separated {sep}; mixed control fits its form {own}", flush=True)
    if os.environ["STAGE"] == "real" and sep and own:
        rules_clean(ROUND)
        z = r520.exclusion(r520.lp2(), texts=acc)
        print(f"LP2: fits {[k for k, v in z.items() if v >= -BAR]}; all z {z}", flush=True)


if __name__ == "__main__":
    main()
