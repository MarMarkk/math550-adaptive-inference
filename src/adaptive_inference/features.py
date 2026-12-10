"""Turn the generation bank into per-action answers, token costs and controller features."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .bank import Bank
from .parsing import NUMBER, parse, vote


def first_draft_features(draft: dict, question: str, prompt_tokens: int, first_answer_valid: bool,
                         max_new_tokens: int) -> list:
    """What the controller may look at: only the question and the first draft."""
    return [draft["score"], draft["tokens"], prompt_tokens,
            len(re.findall(NUMBER, question)), len(re.findall(NUMBER, draft["text"])),
            draft["tokens"] >= max_new_tokens, first_answer_valid]


def action_arrays(questions: pd.DataFrame, bank: Bank, fallback: bool, synthetic: bool,
                  max_new_tokens: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(answers, input_tokens, output_tokens, features)``.

    The first three have one column per action in ``config.ACTIONS``. Every action starts
    from the same first completion, and each additional call counts both its input and
    its generated tokens.
    """
    answers, incoming, outgoing, features = [], [], [], []
    for i, (samples, branch) in enumerate(zip(bank.candidates, bank.branches)):
        initial = [(s["answer"] if synthetic else parse(s["text"], fallback)) for s in samples]
        draft = samples[0]
        revised = parse(branch["revise"]["text"], fallback)
        rewritten = parse(branch["rewrite"]["text"], fallback)
        answers.append([initial[0], vote(initial[:3]), vote(initial[:5]), revised, rewritten])
        n = bank.initial_inputs[i]
        incoming.append([n, 3 * n, 5 * n,
                         n + branch["critique"]["input_tokens"] + branch["revise"]["input_tokens"],
                         n + branch["rewrite"]["input_tokens"]])
        outgoing.append([draft["tokens"], sum(s["tokens"] for s in samples[:3]),
                         sum(s["tokens"] for s in samples),
                         draft["tokens"] + branch["critique"]["output_tokens"] + branch["revise"]["output_tokens"],
                         draft["tokens"] + branch["rewrite"]["output_tokens"]])
        features.append(first_draft_features(draft, questions.iloc[i].question, n,
                                             initial[0] is not None, max_new_tokens))
    return (np.array(answers, dtype=object), np.array(incoming), np.array(outgoing),
            np.array(features, dtype=float))
