"""Run the whole experiment end to end."""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import plots
from .bank import BankBuilder
from .config import MAIN, Config
from .data import load_p1_questions, load_questions
from .generation import check_cuda
from .routing import Split, evaluate_routing
from .stopping import evaluate_stopping
from .transfer import evaluate_p1, matched_main_ids


def _show(title: str, table: pd.DataFrame) -> None:
    print(f"\n== {title}")
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_rows", 200):
        print(table.round(3).to_string())


def _save(tables: dict[str, pd.DataFrame], folder, index: bool = False) -> None:
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=index)


def run(cfg: Config, verbose: bool = True) -> dict[str, pd.DataFrame]:
    """Generate (or replay) every output, evaluate all policies, and write CSVs and figures
    to ``cfg.out``. Returns every result table by name."""
    cfg.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    if not cfg.synthetic and not cfg.replay:
        check_cuda()

    # Settings first: with --replay this fails fast if the cache is missing.
    builder = BankBuilder(cfg)

    # 1. Data. The same rng then drives synthetic responses, so keep this order.
    questions = load_questions(cfg, rng)
    if verbose:
        _show("Questions per split", questions.groupby("split").size().rename("questions").to_frame())

    # 2-3. Shared bank of candidates and paired action outcomes.
    bank = builder.build(questions, rng)
    split = Split.from_questions(questions, cfg.seed)

    # 4-5. Routing.
    tables = evaluate_routing(cfg, questions, bank, split)
    _save(tables, cfg.out)
    plt.close(plots.routing_accuracy_vs_tokens(tables["routing_results"], cfg.out / "routing_accuracy_vs_tokens.png"))
    if verbose:
        results = tables["routing_results"]
        _show("Routing (strict parser, fixed actions and 75% budget)",
              results[(results.parser == "strict") & results.budget_ratio.isin([0, MAIN])])
        _show("Learned router contrasts at the 75% budget", tables["routing_contrasts"])
        _show("Action mechanisms", tables["action_mechanisms"])
        _show("Matched transfer (symbolic minus original)", tables["matched_transfer"])

    # P1 transfer extension (full study only).
    p1_questions: Optional[pd.DataFrame] = None
    p1_bank = None
    main_ids = None
    if cfg.run_p1:
        p1_questions, selected_groups = load_p1_questions(cfg, questions)
        p1_bank = builder.build_p1(p1_questions, bank.key)
        print(f"P1: {len(p1_questions)} questions from {len(selected_groups)} shared templates")
        p1_tables = evaluate_p1(cfg, questions, bank, p1_questions, p1_bank, selected_groups, split)
        folder = p1_bank.extra["dir"]
        p1_tables["summary"].to_csv(folder / "summary.csv")
        _save({k: v for k, v in p1_tables.items() if k != "summary"}, folder)
        all_questions = pd.concat([questions, p1_questions], ignore_index=True)
        main_ids = matched_main_ids(all_questions, selected_groups, cfg)
        tables.update({f"p1_{k}": v for k, v in p1_tables.items()})
        if verbose:
            _show("P1 summary", p1_tables["summary"])
            _show("P1 minus matched main (strict)", p1_tables["paired_contrasts"].query("parser == 'strict'"))

    # 7-8. Sequential stopping.
    stop_tables = evaluate_stopping(cfg, questions, bank, split, p1_questions, p1_bank, main_ids)
    _save(stop_tables, cfg.out)
    stop_table = stop_tables["stopping_results"]
    plt.close(plots.stopping_accuracy_vs_tokens(stop_table, cfg.out / "stopping_accuracy_vs_tokens.png"))
    plt.close(plots.stopping_stage_distribution(stop_table, cfg.out / "stopping_stage_distribution.png"))
    plt.close(plots.stopping_gain_by_agreement(stop_tables["stopping_agreement"],
                                               cfg.out / "stopping_gain_by_agreement.png"))
    tables.update(stop_tables)
    if verbose:
        _show("Stopping (strict parser)",
              stop_table[(stop_table.parser == "strict") & stop_table.budget_ratio.isin([0, MAIN])])
        _show("Sequential minus baseline (strict)", stop_tables["stopping_paired"].query("parser == 'strict'"))
        _show("Agreement diagnostics (strict)", stop_tables["stopping_agreement"].query("parser == 'strict'"))
        print(f"\nResults written to {cfg.out.resolve()}")
    return tables
