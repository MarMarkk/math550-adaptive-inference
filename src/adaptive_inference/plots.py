"""Figures. Each function saves a PNG and returns the figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import MAIN  # noqa: E402
from .stopping import PATTERNS  # noqa: E402

POLICY_NAMES = {
    "Sequential ridge": "Sequential",
    "One-shot ridge (SC only)": "One-shot",
    "Agreement stop": "Agreement",
}
SPLIT_NAMES = {
    "original": "GSM8K originals",
    "symbolic": "GSM-Symbolic",
    "matched_main": "Matched main",
    "p1": "Matched P1",
}


def routing_accuracy_vs_tokens(results: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey=True, constrained_layout=True)
    for ax, ((parser, split), panel) in zip(axes.flat, results.groupby(["parser", "split"])):
        for name, points in panel.groupby("policy"):
            points = points.sort_values("tokens")
            ax.plot(points.tokens, 100 * points.accuracy, marker="o", label=name)
        ax.set(title=f"{split} / {parser}", xlabel="Mean total tokens per question", ylabel="Exact match (%)")
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=7)
    fig.savefig(path, dpi=180)
    return fig


def stopping_accuracy_vs_tokens(stop_table: pd.DataFrame, path: Path):
    strict = stop_table.query("parser == 'strict'")
    splits = strict.split.unique()
    fig, axes = plt.subplots(1, len(splits), figsize=(4 * len(splits), 4), sharey=True,
                             squeeze=False, constrained_layout=True)
    axes = axes[0]
    for ax, (split, panel) in zip(axes, strict.groupby("split")):
        for name, points in panel.groupby("policy"):
            points = points.sort_values("tokens")
            ax.plot(points.tokens, 100 * points.accuracy, marker="o", label=name)
        ax.set(title=split, xlabel="Mean total tokens per question")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Exact match (%)")
    axes[-1].legend(fontsize=7)
    fig.savefig(path, dpi=180)
    return fig


def _panels(table: pd.DataFrame) -> list[str]:
    return [split for split in SPLIT_NAMES if split in table["split"].unique()]


def stopping_stage_distribution(stop_table: pd.DataFrame, path: Path):
    """Where each policy stops at the primary calibration setting."""
    panels = _panels(stop_table)
    stage_data = stop_table.loc[
        stop_table["parser"].eq("strict")
        & stop_table["policy"].isin(POLICY_NAMES)
        & (stop_table["budget_ratio"].eq(MAIN) | stop_table["policy"].eq("Agreement stop"))
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.7 * len(panels), 4.2),
                             sharey=True, squeeze=False, constrained_layout=True)
    for ax, split in zip(axes[0], panels):
        panel = (stage_data.loc[stage_data["split"].eq(split)]
                 .set_index("policy").loc[list(POLICY_NAMES), ["stop_at_1", "stop_at_3", "stop_at_5"]]
                 .mul(100).rename(index=POLICY_NAMES))
        panel.columns = ["1 answer", "3 answers", "5 answers"]
        panel.plot.bar(stacked=True, ax=ax, rot=0, legend=False, color=["#4C78A8", "#72B7B2", "#F58518"])
        ax.set(title=SPLIT_NAMES[split], xlabel="", ylim=(0, 100))
    axes[0, 0].set_ylabel("Questions (%)")
    axes[0, -1].legend(title="Stopped after", loc="best")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    return fig


def stopping_gain_by_agreement(stop_agreement: pd.DataFrame, path: Path):
    """Correctness changes from three to five votes, by agreement among the first three."""
    panels = _panels(stop_agreement)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.6),
                             sharex=True, squeeze=False, constrained_layout=True)
    for ax, split in zip(axes[0], panels):
        panel = (stop_agreement.loc[stop_agreement["parser"].eq("strict") & stop_agreement["split"].eq(split)]
                 .set_index("agreement").reindex(PATTERNS).dropna(subset=["questions"]))
        positions = np.arange(len(panel))
        ax.barh(positions, 100 * panel["wrong_to_correct"], color="#2A9D8F", label="Incorrect → correct")
        ax.barh(positions, -100 * panel["correct_to_wrong"], color="#E76F51", label="Correct → incorrect")
        ax.set_yticks(positions)
        ax.set_yticklabels([f"{pattern} (n={int(row.questions)})\n3-vote accuracy {row.accuracy_at_3:.0%}"
                            for pattern, row in panel.iterrows()])
        ax.axvline(0, color="#222222", linewidth=.8)
        ax.invert_yaxis()
        ax.set(title=SPLIT_NAMES[split], xlabel="Share of group (%)")
    axes[0, -1].legend(loc="best", fontsize=8)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    return fig
