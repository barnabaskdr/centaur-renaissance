"""Draw the paper's two figures into `work/07-render/fig/` as PDF (for arXiv) and PNG: every language's input premium
on the three closed counters, and each model's output premium against the billed input premium of the same requests.
Needs `uv sync --group plots`."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from paper_numbers import COUNTERS, EU, paired

from token_tax.config import languages
from token_tax.store import WORK, step_dir

INK, INK2, RULE = "#191919", "#666666", "#cccccc"
COUNTER_STYLE = {
    "claude": ("Anthropic", "#c15f3c", "o"),  # Claude's darker terracotta, 4.3:1 on white where #d97757 is 3:1
    "gpt": ("OpenAI", "#191919", "s"),  # the logo's black
    "gemini": ("Google", "#4285f4", "^"),
}
CLOSED, OPEN = "#555555", "#8e44ad"  # grey and purple, no vendor's colour, so figure 2 reads as no vendor
OPEN_MODELS = {"deepseek-v4-pro-0813", "qwen3.8-27b", "gpt-oss-120b", "mistral-small-2603"}
SOURCES = (("ntrex", "article", "News"), ("eurlex", "act", "Whole EU acts"))
NAMES = {lang.iso: lang.name for lang in languages()}

plt.rcParams.update(
    {"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2}
)


def save(fig: plt.Figure, *, name: str) -> None:
    """Save a figure as PDF and PNG in the step's fig folder."""
    out = step_dir(step="07-render") / "fig"
    out.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def input_premium(ratios: pl.DataFrame) -> None:
    """Figure 1: one row per language, sorted by its mean news premium over the three counters."""
    closed = ratios.filter(pl.col("model").is_in(list(COUNTERS.values())), pl.col("lang").is_in(EU))
    order = (
        closed.filter(pl.col("source") == "ntrex").group_by("lang").agg(pl.col("ratio").mean()).sort("ratio")["lang"]
    ).to_list()
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 4.6), sharey=True, constrained_layout=True)
    for ax, (source, _, title) in zip(axs, SOURCES, strict=True):
        part = closed.filter(pl.col("source") == source)
        for j, (key, model) in enumerate(COUNTERS.items()):
            label, colour, marker = COUNTER_STYLE[key]
            nudge = (j - (len(COUNTERS) - 1) / 2) * 0.22  # separates counters that agree on a language
            rows = dict(part.filter(pl.col("model") == model).select("lang", "ratio").iter_rows())
            ys = [i for i, lang in enumerate(order) if lang in rows]
            xs, yn = [rows[order[i]] for i in ys], [y + nudge for y in ys]
            ax.scatter(xs, yn, s=18, color=colour, marker=marker, label=label, zorder=3)
        ax.axvline(1.0, color=INK2, lw=0.8)
        ax.axhspan(order.index("hu") - 0.5, order.index("hu") + 0.5, color="#f0f0f0", zorder=0)
        ax.grid(axis="y", color=RULE, lw=0.4)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Input tokens relative to English (English = 1)")
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_yticks(range(len(order)), [NAMES[lang] for lang in order])
    axs[0].get_yticklabels()[order.index("hu")].set_fontweight("bold")
    axs[0].set_ylim(-0.7, len(order) - 0.3)
    axs[1].legend(frameon=False, loc="lower right")
    save(fig=fig, name="fig1_input_premium")


def output_vs_input() -> None:
    """Figure 2: one point per model and language, the answer's premium against its requests' billed input premium."""
    out = paired(answers=pl.read_parquet(WORK / "06-output-side" / "result.parquet"))
    eu = out.filter(pl.col("lang").is_in(EU)).with_columns(open=pl.col("model").is_in(list(OPEN_MODELS)))
    values = [*eu["input"].to_list(), *eu["total"].to_list()]
    lo, hi = min(*values, 1.0) / 1.08, max(values) * 1.08  # one log scale for both panels, no edge marker clipped
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.7), constrained_layout=True)
    for ax, kind, title in zip(axs, ("article", "act"), ("News tasks", "Tasks on short EU acts"), strict=True):
        both = eu.filter(pl.col("kind") == kind)
        # Shape and fill carry the split as well as colour: grey filled discs against hollow purple triangles.
        rows = both.filter(~pl.col("open"))
        ax.scatter(
            rows["input"], rows["total"], s=12, color=CLOSED, marker="o", alpha=0.7, lw=0, label="Closed models (5)"
        )
        rows = both.filter(pl.col("open"))
        ax.scatter(
            rows["input"],
            rows["total"],
            s=18,
            facecolor="none",
            edgecolor=OPEN,
            marker="^",
            lw=0.8,
            label="Open-weight models (4)",
        )
        hu = both.filter(pl.col("lang") == "hu")
        ax.scatter(hu["input"], hu["total"], s=55, facecolor="none", edgecolor=INK, lw=0.9, label="Hungarian")
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8, ls="--", label="Answer grows as much as input")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ticks = [t for t in (0.75, 1, 1.5, 2, 3, 4) if lo <= t <= hi]
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks], minor=False)
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks], minor=False)
        ax.minorticks_off()
        ax.set_aspect("equal")
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Input tokens of the same requests,\nrelative to English (log scale)")
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("Output tokens relative to English (log scale)")
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, loc="outside lower center", ncol=2)
    save(fig=fig, name="fig2_output_vs_input")


def main() -> None:
    """Draw both figures from the step outputs."""
    ratios = pl.read_parquet(WORK / "05-derive" / "ratios.parquet")
    input_premium(ratios=ratios)
    output_vs_input()


if __name__ == "__main__":
    main()
