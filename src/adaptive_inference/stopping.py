"""Sequential stopping over cached samples: stop after 1, 3 or 5 answers.

At stage 3 a ridge model estimates the benefit and extra cost of going from three to five
samples, using only the first three responses. At stage 1 another estimates the gain and
cost of entering stage 3 and then following that rule. Stage-1 targets come from out-of-fold
stage-3 decisions on the GSM8K fit questions; stage 3 is then refit on the whole fit set.
Token penalties are chosen on the separate calibration set.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .bank import Bank
from .config import MAIN, RATIOS, Config
from .features import first_draft_features
from .parsing import NUMBER, parse, vote
from .routing import Split, pick, ridge

SIZES = np.array([1, 3, 5])
PENALTIES = np.r_[0, np.geomspace(1e-6, .1, 80)]
PATTERNS = ["3–0", "2–1", "1–1–1", "Contains invalid"]


def _predict(features, target, training, evaluation):
    return ridge().fit(features[training], target[training]).predict(features[evaluation])


def stop_arrays(questions: pd.DataFrame, bank: Bank, fallback: bool, synthetic: bool, max_new_tokens: int):
    """Return stage-1 features, stage-3 features, correctness and cost at 1/3/5 samples,
    and the agreement pattern among the first three answers."""
    first, third, answers, costs, patterns = [], [], [], [], []
    for samples, row, prompt_size in zip(bank.candidates, questions.itertuples(), bank.initial_inputs):
        parsed = [s["answer"] if synthetic else parse(s["text"], fallback) for s in samples]
        f = first_draft_features(samples[0], row.question, prompt_size, parsed[0] is not None, max_new_tokens)
        counts = Counter(a for a in parsed[:3] if a is not None)
        ranked = sorted(counts.values(), reverse=True) + [0, 0]
        lengths = [s["tokens"] for s in samples[:3]]
        third.append(f + [sum(counts.values()), ranked[0], ranked[0] - ranked[1], np.mean(lengths), max(lengths)])
        first.append(f)
        patterns.append("Contains invalid" if sum(counts.values()) < 3 else
                        {3: "3–0", 2: "2–1", 1: "1–1–1"}[ranked[0]])
        answers.append([vote(parsed[:k]) for k in SIZES])
        costs.append([k * prompt_size + sum(s["tokens"] for s in samples[:k]) for k in SIZES])
    correct = (np.array(answers, object) == questions.gold.to_numpy()[:, None]).astype(float)
    return (np.asarray(first, float), np.asarray(third, float), correct,
            np.asarray(costs), np.asarray(patterns))


def stopping_grids(x1, x3, correct, costs, split: Split, seed: int):
    """Sequential and one-shot policies, one per token penalty, each ending with always-accept."""
    fit = split.fit
    rows = np.arange(len(correct))
    folds = list(KFold(n_splits=5, shuffle=True, random_state=seed).split(fit))
    target3 = np.column_stack([correct[:, 2] - correct[:, 1], costs[:, 2] - costs[:, 1]])
    oof = np.empty((len(fit), 2))
    for train_fold, held_fold in folds:
        oof[held_fold] = _predict(x3, target3, fit[train_fold], fit[held_fold])
    full = _predict(x3, target3, fit, rows)
    proceed_oof = oof[:, :1].clip(-1, 1) > oof[:, 1:].clip(1) * PENALTIES
    proceed_full = full[:, :1].clip(-1, 1) > full[:, 1:].clip(1) * PENALTIES

    # Each column is the downstream stage-3 policy for one token penalty.
    train_action = 1 + proceed_oof.astype(int)
    train_gain = correct[fit[:, None], train_action] - correct[fit, :1]
    train_cost = costs[fit[:, None], train_action] - costs[fit, :1]
    targets = np.zeros((len(rows), 2 * len(PENALTIES)))
    targets[fit] = np.hstack([train_gain, train_cost])
    gain, cost = np.hsplit(_predict(x1, targets, fit, rows), 2)
    proceed1 = gain.clip(-1, 1) > cost.clip(1) * PENALTIES
    sequential = np.where(proceed1, 1 + proceed_full.astype(int), 0).T

    one_gain = _predict(x1, correct[:, 1:] - correct[:, :1], fit, rows).clip(-1, 1)
    one_cost = _predict(x1, costs[:, 1:] - costs[:, :1], fit, rows).clip(1)
    one_shot = [np.argmax(np.column_stack([np.zeros(len(rows)), one_gain - lam * one_cost]), axis=1)
                for lam in PENALTIES]
    accept = np.zeros(len(rows), dtype=int)
    return list(sequential) + [accept], one_shot + [accept]


def evaluate_stopping(cfg: Config, questions: pd.DataFrame, bank: Bank, split: Split,
                      p1_questions: Optional[pd.DataFrame] = None, p1_bank: Optional[Bank] = None,
                      main_ids: Optional[np.ndarray] = None) -> dict[str, pd.DataFrame]:
    """Compare sequential stopping with a one-shot router, fixed sampling and an agreement rule.

    When P1 data is given, P1 and its matched main subset use the GSM8K policies without
    further calibration.
    """
    tests = {s: questions.index[questions.split == s].to_numpy() for s in ("original", "symbolic")}
    if p1_questions is not None:
        assert p1_bank is not None and main_ids is not None
        all_questions = pd.concat([questions, p1_questions], ignore_index=True)
        all_bank = bank + p1_bank
        tests["matched_main"] = np.asarray(main_ids)
        tests["p1"] = np.arange(len(questions), len(all_questions))
    else:
        all_questions, all_bank = questions, bank
    groups = all_questions.group.to_numpy()

    metrics, pairs, diagnostics = [], [], []
    rng = np.random.default_rng(cfg.seed + 91)

    def interval(difference, ids):
        values = pd.Series(difference).groupby(groups[ids]).mean().to_numpy()
        draws = rng.choice(values, (3000, len(values)), replace=True).mean(1)
        return values.mean(), *np.quantile(draws, [.025, .975])

    for fallback in (False, True):
        parser = "fallback" if fallback else "strict"
        x1, x3, y, costs, patterns = stop_arrays(all_questions, all_bank, fallback, cfg.synthetic,
                                                 cfg.max_new_tokens)
        sequential, one_shot = stopping_grids(x1, x3, y, costs, split, cfg.seed)
        fixed = {"Accept": np.zeros(len(y), int), "SC-3": np.ones(len(y), int),
                 "SC-5": np.full(len(y), 2), "Agreement stop": np.where(patterns == "3–0", 1, 2)}
        families = {"Sequential ridge": sequential, "One-shot ridge (SC only)": one_shot}
        policies = [(name, 0., np.nan, action) for name, action in fixed.items()]
        for ratio in RATIOS:
            cap = costs[split.cal, 0].mean() + ratio * (costs[split.cal, 2] - costs[split.cal, 0]).mean()
            for name, grid in families.items():
                policies.append((name, ratio, cap, pick(grid, y, costs, cap, split)))
        for split_name, ids in tests.items():
            for name, ratio, cap, action in policies:
                choice = action[ids]
                metrics.append(dict(parser=parser, split=split_name, policy=name,
                                    budget_ratio=ratio, calibration_cap=cap,
                                    accuracy=y[ids, choice].mean(), tokens=costs[ids, choice].mean(),
                                    stop_at_1=(choice == 0).mean(), stop_at_3=(choice == 1).mean(),
                                    stop_at_5=(choice == 2).mean()))
            primary = {name: action[ids] for name, ratio, _, action in policies if ratio == MAIN}
            seq = primary["Sequential ridge"]
            for name, other in {**{k: v[ids] for k, v in fixed.items()}, **primary}.items():
                if name == "Sequential ridge":
                    continue
                for metric, delta in [("accuracy_pp", 100 * (y[ids, seq] - y[ids, other])),
                                      ("tokens", costs[ids, seq] - costs[ids, other])]:
                    mean, low, high = interval(delta, ids)
                    pairs.append(dict(parser=parser, split=split_name, comparison=name, metric=metric,
                                      sequential_minus_baseline=mean, low_95=low, high_95=high))
            for pattern in np.unique(patterns[ids]):
                group = ids[patterns[ids] == pattern]
                diagnostics.append(dict(parser=parser, split=split_name, agreement=pattern,
                                        questions=len(group), accuracy_at_3=y[group, 1].mean(),
                                        wrong_to_correct=((y[group, 1] == 0) & (y[group, 2] == 1)).mean(),
                                        correct_to_wrong=((y[group, 1] == 1) & (y[group, 2] == 0)).mean(),
                                        extra_tokens=(costs[group, 2] - costs[group, 1]).mean()))
    return {"stopping_results": pd.DataFrame(metrics), "stopping_paired": pd.DataFrame(pairs),
            "stopping_agreement": pd.DataFrame(diagnostics)}
