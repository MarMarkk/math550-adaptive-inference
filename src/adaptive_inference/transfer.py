"""Transfer of the GSM8K-calibrated policies to GSM-Symbolic P1 (one added clause)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .bank import Bank
from .config import ACTIONS, MAIN, Config
from .features import action_arrays
from .routing import Split, choices_for, confidence_choices, pick


def matched_main_ids(all_questions: pd.DataFrame, selected_groups: np.ndarray, cfg: Config) -> np.ndarray:
    """The same number of main-split variants per template as P1 has, for paired comparison."""
    return (
        all_questions[all_questions["split"].eq("symbolic") & all_questions["group"].isin(selected_groups)]
        .groupby("group")
        .sample(n=cfg.p1_per_group, random_state=cfg.seed)
        .index.to_numpy()
    )


def evaluate_p1(cfg: Config, questions: pd.DataFrame, bank: Bank, p1_questions: pd.DataFrame,
                p1_bank: Bank, selected_groups: np.ndarray, split: Split) -> dict[str, pd.DataFrame]:
    all_questions = pd.concat([questions, p1_questions], ignore_index=True)
    all_bank = bank + p1_bank
    arrays = {name: action_arrays(all_questions, all_bank, fallback, cfg.synthetic, cfg.max_new_tokens)
              for name, fallback in [("strict", False), ("fallback", True)]}
    main_ids = matched_main_ids(all_questions, selected_groups, cfg)
    p1_ids = np.arange(len(questions), len(all_questions))
    all_gold = all_questions["gold"].to_numpy()

    records = []
    for parser, (answers, incoming, outgoing, features) in arrays.items():
        correct = answers == all_gold[:, None]
        cost = incoming + outgoing
        # Same 75% budget as the main experiment, computed only on the GSM8K calibration set.
        cap = cost[split.cal, 0].mean() + MAIN * (cost[split.cal, 2].mean() - cost[split.cal, 0].mean())
        policies = {
            "Accept": np.zeros(len(all_questions), dtype=int),
            "SC-5": np.full(len(all_questions), 2, dtype=int),
            "Low confidence": pick(confidence_choices(features, split), correct, cost, cap, split),
            "Learned": pick(choices_for(features, correct, cost, split), correct, cost, cap, split),
        }
        for policy, chosen in policies.items():
            for split_name, ids in [("main", main_ids), ("p1", p1_ids)]:
                for i in ids:
                    action = chosen[i]
                    records.append({
                        "parser": parser, "policy": policy, "split": split_name,
                        "group": all_questions.iloc[i]["group"], "action": ACTIONS[action],
                        "correct": int(correct[i, action]), "tokens": int(cost[i, action]),
                        "extra_compute": int(action != 0),
                    })

    detail = pd.DataFrame(records)
    summary = detail.groupby(["parser", "policy", "split"]).agg(
        accuracy=("correct", "mean"),
        mean_tokens=("tokens", "mean"),
        extra_compute_rate=("extra_compute", "mean"),
    )
    boot_rng = np.random.default_rng(cfg.seed + 72)
    contrasts = []
    for (parser, policy), part in detail.groupby(["parser", "policy"]):
        for metric, scale in [("correct", 100), ("tokens", 1), ("extra_compute", 100)]:
            paired = part.groupby(["group", "split"])[metric].mean().unstack("split")
            assert paired[["main", "p1"]].notna().all().all()
            delta = (paired["p1"] - paired["main"]).to_numpy() * scale
            draws = boot_rng.choice(delta, size=(3000, len(delta)), replace=True).mean(axis=1)
            low, high = np.quantile(draws, [0.025, 0.975])
            contrasts.append({"parser": parser, "policy": policy, "metric": metric,
                              "p1_minus_main": delta.mean(), "low_95": low, "high_95": high,
                              "templates": len(delta)})
    return {"summary": summary, "paired_contrasts": pd.DataFrame(contrasts), "question_actions": detail}
