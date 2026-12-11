"""Round #539: #538 with the Latin mixtures alone, the bar over six models. Stages: screen, real (needs the rules).
Usage: lab.py run cicada-liber-primus liber_primus.statistics.language_word_lengths.latin_mixture_bar
"""

from statistics import NormalDist

from liber_primus.statistics.language_word_lengths import bilingual_interleave as r538

r538.OTHER = {"Latin": r538.OTHER["Latin"]}
r538.BAR = -NormalDist().inv_cdf(0.005 / (len(r538.GRAINS) * len(r538.SHARES)))
r538.ROUND = "539"

if __name__ == "__main__":
    r538.main()
