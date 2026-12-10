"""Learned routing between Accept, self-consistency, Self-Refine and Rewrite.

For each action a ridge regression predicts the paired correctness gain over the first
answer and another predicts the extra token cost, from first-draft features only. A token
penalty trades the two off; the penalty is chosen on a disjoint calibration subset of GSM8K.
Held-out outcomes are used only for evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .bank import Bank
from .config import ACTIONS, MAIN, RATIOS, Config
from .features import action_arrays


@dataclass(frozen=True)
class Split:
    fit: np.ndarray  # dev rows used to fit the regressions
    cal: np.ndarray  # dev rows used to choose penalties and thresholds

    @classmethod
    def from_questions(cls, questions: pd.DataFrame, seed: int) -> "Split":
        rng = np.random.default_rng(seed + 20)
        fit, cal = np.array_split(rng.permutation(questions.index[questions.split == "dev"]), 2)
        return cls(fit, cal)


def ridge() -> object:
    return make_pipeline(StandardScaler(), Ridge(alpha=10.0))


def fit_predictions(features: np.ndarray, target: np.ndarray, fit: np.ndarray) -> np.ndarray:
    return ridge().fit(features[fit], target[fit]).predict(features)


def choices_for(features: np.ndarray, correct: np.ndarray, cost: np.ndarray, split: Split) -> list[np.ndarray]:
    """One action assignment per token penalty, from no penalty to always-accept."""
    delta = correct.astype(float) - correct[:, :1]
    extra = cost - cost[:, :1]
    gain = fit_predictions(features, delta, split.fit).clip(-1, 1)
    spend = fit_predictions(features, extra, split.fit).clip(1)
    gain[:, 0] = 0
    spend[:, 0] = 0
    penalties = np.r_[0, np.geomspace(1e-6, 0.1, 160), np.inf]
    routers = [np.argmax(gain - penalty * spend, axis=1) for penalty in penalties[:-1]]
    routers.append(np.zeros(len(features), dtype=int))
    return routers


def confidence_choices(features: np.ndarray, split: Split) -> list[np.ndarray]:
    """Baseline: take one fixed action whenever the first draft's confidence is low."""
    confidence = features[:, 0].copy()
    confidence[features[:, -1] == 0] = -np.inf
    finite_cal = confidence[split.cal][np.isfinite(confidence[split.cal])]
    thresholds = np.quantile(finite_cal, np.linspace(0, 1, 21)) if len(finite_cal) else []
    return [np.zeros(len(features), dtype=int)] + [
        np.where(confidence <= t, action, 0)
        for action in range(1, len(ACTIONS)) for t in [*thresholds, -np.inf, np.inf]
    ]


def pick(grid: Sequence[np.ndarray], correct: np.ndarray, cost: np.ndarray, cap: float,
         split: Split) -> np.ndarray:
    """Most accurate assignment within the calibration budget, or the cheapest if none fits."""
    cal = split.cal
    points = [(correct[cal, action[cal]].mean(), cost[cal, action[cal]].mean(), action) for action in grid]
    feasible = [point for point in points if point[1] <= cap + 1e-9]
    if feasible:
        return min(feasible, key=lambda x: (-x[0], x[1]))[2]
    return min(points, key=lambda x: (x[1], -x[0]))[2]


def fixed_mixture(correct: np.ndarray, cost: np.ndarray, cap: float, split: Split) -> tuple:
    """Best content-independent randomization of at most two fixed actions at the budget.

    Returns ``(i, j, w)``: take action ``j`` with probability ``w``, else action ``i``.
    """
    acc, spend = correct[split.cal].mean(0), cost[split.cal].mean(0)
    options = [(acc[i], spend[i], i, i, 0.0) for i in range(len(ACTIONS)) if spend[i] <= cap]
    for i, j in combinations(np.argsort(spend), 2):
        if spend[i] <= cap < spend[j]:
            w = (cap - spend[i]) / (spend[j] - spend[i])
            options.append(((1 - w) * acc[i] + w * acc[j], cap, i, j, w))
    return max(options, key=lambda x: (x[0], -x[1]))[2:] if options else (0, 0, 0.0)


def cluster_ci(values, groups, rng: np.random.Generator, draws: int = 3000) -> np.ndarray:
    """Mean and 95% bootstrap interval in percentage points, resampling template groups."""
    grouped = pd.Series(values).groupby(groups).mean().to_numpy()
    samples = rng.choice(grouped, size=(draws, len(grouped)), replace=True).mean(1)
    return 100 * np.r_[grouped.mean(), np.quantile(samples, [0.025, 0.975])]


def oracle(correct: np.ndarray, cost: np.ndarray, budget: float) -> float:
    """Label-aware upper bound: buy the cheapest recoveries first within the same budget."""
    cheapest = cost.min(1)
    cheapest_correct = np.where(correct, cost, np.inf).min(1)
    extra = cheapest_correct - cheapest
    reachable = np.sort(extra[np.isfinite(extra)])
    allowance = max(0, budget * len(cost) - cheapest.sum())
    return np.sum(np.cumsum(reachable) <= allowance + 1e-8) / len(cost)


def evaluate_routing(cfg: Config, questions: pd.DataFrame, bank: Bank, split: Split) -> dict[str, pd.DataFrame]:
    """Replay every policy on the held-out splits under strict and fallback parsing."""
    metrics, contrasts, mechanisms, transfer, routing = [], [], [], [], []
    boot_rng = np.random.default_rng(cfg.seed + 21)
    tests = {s: questions.index[questions.split == s].to_numpy() for s in ("original", "symbolic")}
    gold = questions.gold.to_numpy()
    group_ids = questions.group.to_numpy()
    eye = np.eye(len(ACTIONS))

    for fallback in (False, True):
        parser = "fallback" if fallback else "strict"
        answers, incoming, outgoing, x = action_arrays(questions, bank, fallback, cfg.synthetic,
                                                       cfg.max_new_tokens)
        correct = answers == gold[:, None]
        cost = incoming + outgoing
        invalid = answers == None  # noqa: E711 - elementwise on an object array
        models = {
            "Learned": choices_for(x, correct, cost, split),
            "Learned without parse flag": choices_for(x[:, :-1], correct, cost, split),
            "Low confidence": confidence_choices(x, split),
        }
        cap0, cap5 = cost[split.cal, 0].mean(), cost[split.cal, 2].mean()
        if not fallback:
            print(f"Development fit: {len(split.fit)} | calibration: {len(split.cal)}")
        for split_name, ids in tests.items():
            def record(policy, ratio, weights, cap=np.nan):
                def average(matrix):
                    return (matrix[ids] * weights).sum(1).mean()
                metrics.append(dict(parser=parser, split=split_name, policy=policy, budget_ratio=ratio,
                                    accuracy=average(correct), tokens=average(cost),
                                    input_tokens=average(incoming), output_tokens=average(outgoing),
                                    invalid_rate=average(invalid), calibration_cap=cap))

            first_valid = ~invalid[ids, 0]
            for action, name in enumerate(ACTIONS):
                record(name, 0, np.broadcast_to(eye[action], (len(ids), len(ACTIONS))))
                mechanisms.append(dict(
                    parser=parser, split=split_name, policy=name,
                    invalid_to_correct=(~first_valid & correct[ids, action]).mean(),
                    wrong_to_correct=(first_valid & ~correct[ids, 0] & correct[ids, action]).mean(),
                    correct_to_wrong=(correct[ids, 0] & ~correct[ids, action]).mean()))
            for ratio in RATIOS:
                cap = cap0 + ratio * (cap5 - cap0)
                selected = {}
                for name, grid in models.items():
                    a = pick(grid, correct, cost, cap, split)[ids]
                    selected[name] = a
                    record(name, ratio, eye[a], cap)
                a = selected["Learned"]
                # Shuffled control: same action frequencies, assigned independently of content.
                shuffled = np.broadcast_to(eye[a].mean(0), (len(ids), len(ACTIONS)))
                record("Shuffled learned", ratio, shuffled, cap)
                i, j, w = fixed_mixture(correct, cost, cap, split)
                mix = np.broadcast_to((1 - w) * eye[i] + w * eye[j], shuffled.shape)
                record("Fixed mixture", ratio, mix, cap)
                if ratio != MAIN:
                    continue
                actual = correct[ids, a]
                oracle_acc = oracle(correct[ids], cost[ids], cost[ids, a].mean())
                for name, baseline in [("Shuffled learned", (correct[ids] * shuffled).sum(1)),
                                       ("Fixed mixture", (correct[ids] * mix).sum(1)),
                                       ("Low confidence", correct[ids, selected["Low confidence"]]),
                                       ("SC-5", correct[ids, 2])]:
                    mean, lo, hi = cluster_ci(actual.astype(float) - baseline, group_ids[ids], boot_rng)
                    contrasts.append(dict(parser=parser, split=split_name, comparison=name,
                                          gap_pp=mean, low_pp=lo, high_pp=hi, oracle_accuracy=oracle_acc))
                for idx, action in zip(ids, a):
                    routing.append(dict(parser=parser, split=split_name, row=idx, group=group_ids[idx],
                                        action=ACTIONS[action], correct=correct[idx, action],
                                        tokens=cost[idx, action], first_valid=answers[idx, 0] is not None))

    results = pd.DataFrame(metrics)
    routes = pd.DataFrame(routing)
    for parser, rows in routes.groupby("parser"):
        orig = rows[rows.split == "original"].set_index("group")
        sym = rows[rows.split == "symbolic"].merge(orig[["correct", "tokens", "action"]], how="left",
                                                  left_on="group", right_index=True,
                                                  suffixes=("", "_original"))
        delta = sym.correct.astype(float) - sym.correct_original
        mean, lo, hi = cluster_ci(delta, sym.group, boot_rng)
        transfer.append(dict(parser=parser, symbolic_minus_original_pp=mean, low_pp=lo, high_pp=hi,
                             mean_extra_tokens=(sym.tokens - sym.tokens_original).mean(),
                             action_changed=(sym.action != sym.action_original).mean()))
    return {"routing_results": results, "routing_contrasts": pd.DataFrame(contrasts),
            "action_mechanisms": pd.DataFrame(mechanisms), "matched_transfer": pd.DataFrame(transfer),
            "question_routes": routes}
