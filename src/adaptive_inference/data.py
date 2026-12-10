"""Question sets: GSM8K development data, GSM-Symbolic originals/variants and P1."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .parsing import extract


def synthetic_questions() -> pd.DataFrame:
    rows = [
        dict(split=split, group=i, instance=j, question=f"Compute {i}+{j}.", gold=str(i + j))
        for split, count, variants in [("dev", 20, 1), ("original", 12, 1), ("symbolic", 12, 2)]
        for i in range(count)
        for j in range(variants)
    ]
    return pd.DataFrame(rows)


def load_questions(cfg: Config, rng: np.random.Generator) -> pd.DataFrame:
    """Build the evaluation split.

    Calibration uses a random subset of GSM8K train. Testing uses the GSM8K originals of
    randomly chosen GSM-Symbolic templates and several variants of each template.
    """
    if cfg.synthetic:
        questions = synthetic_questions()
    else:
        from datasets import load_dataset

        dev_n, group_n, variants_n = (24, 12, 2) if cfg.pilot else (200, 100, 3)
        train = load_dataset("openai/gsm8k", "main", split="train")
        sym = load_dataset("apple/GSM-Symbolic", "main", split="test").to_pandas()
        # The order of the two rng draws below is part of the experiment's seed contract.
        groups = rng.choice(sorted(sym.original_id.unique()), group_n, replace=False)
        rows = [
            dict(split="dev", group=int(i), instance=-1, question=train[int(i)]["question"],
                 gold=extract(train[int(i)]["answer"]))
            for i in rng.choice(len(train), dev_n, replace=False)
        ]
        for group in groups:
            variants = sym[sym.original_id == group].sample(n=variants_n, random_state=cfg.seed)
            first = variants.iloc[0]
            rows.append(dict(split="original", group=int(group), instance=-1,
                             question=first.original_question, gold=extract(first.original_answer)))
            rows.extend(dict(split="symbolic", group=int(group), instance=int(row.instance),
                             question=row.question, gold=extract(row.answer))
                        for row in variants.itertuples())
        questions = pd.DataFrame(rows)
    if not questions.gold.notna().all():
        raise ValueError("Some gold answers could not be parsed.")
    return questions


def load_p1_questions(cfg: Config, questions: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Sample GSM-Symbolic P1 (one extra clause) questions from templates in the main split."""
    from datasets import load_dataset

    p1 = load_dataset("apple/GSM-Symbolic", "p1", split="test").to_pandas()
    main_groups = questions.loc[questions["split"].eq("symbolic"), "group"]
    counts = p1.groupby("original_id").size()
    eligible = sorted(set(main_groups) & set(counts[counts >= cfg.p1_per_group].index))
    if not eligible:
        raise ValueError("The main split shares no templates with P1.")

    rng = np.random.default_rng(cfg.seed + 71)
    selected_groups = rng.choice(eligible, size=min(cfg.p1_groups, len(eligible)), replace=False)
    p1_questions = (
        p1[p1["original_id"].isin(selected_groups)]
        .groupby("original_id")
        .sample(n=cfg.p1_per_group, random_state=cfg.seed)
        .sort_values(["original_id", "instance"])
        .rename(columns={"original_id": "group"})
        [["group", "instance", "question", "answer"]]
        .reset_index(drop=True)
    )
    p1_questions["gold"] = p1_questions.pop("answer").map(extract)
    p1_questions["split"] = "p1"
    if not p1_questions["gold"].notna().all():
        raise ValueError("Some P1 gold answers could not be parsed.")
    return p1_questions, selected_groups
