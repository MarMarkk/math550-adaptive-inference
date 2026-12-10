"""Generate (or load from cache) every model output the experiment replays.

All candidates and action branches are generated once so that policies can be compared
offline on identical inputs. Cache file names are hashes of everything that determines
their contents, so changing a setting never reuses stale outputs.

* ``candidates_<key>.json``: ``k`` sampled first-stage responses per question.
* ``routing_<id>/NNNNN.json``: critique, revision and rewrite responses, one file per batch.
* ``p1_transfer_<id>/NNNNN.json``: candidates, prompt sizes and branches for P1 questions.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from .config import Config
from .generation import Generator, model_revision
from .prompts import SYSTEM, action_prompts, conversation

SETTINGS_FILE = "generation_settings.json"


@dataclass
class Bank:
    """Model outputs for a list of questions, row-aligned with the question table."""

    candidates: list[list[dict[str, Any]]]
    branches: list[dict[str, dict[str, Any]]]
    initial_inputs: list[int]
    key: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def __add__(self, other: "Bank") -> "Bank":
        return Bank(list(self.candidates) + list(other.candidates),
                    list(self.branches) + list(other.branches),
                    list(self.initial_inputs) + list(other.initial_inputs))


def _write_atomic(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(path)


def _missing(path: Path) -> FileNotFoundError:
    return FileNotFoundError(f"--replay needs the cached file {path}, which does not exist. "
                             "Run without --replay on a GPU machine first.")


class BankBuilder:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.prompts = action_prompts(cfg.synthetic)
        self.settings: Optional[dict[str, Any]] = None
        self.generator: Optional[Generator] = None
        if not cfg.synthetic:
            self.settings = self._settings()
            self.generator = Generator(cfg, self.settings["revision"])

    def _settings(self) -> dict[str, Any]:
        cfg = self.cfg
        path = cfg.out / SETTINGS_FILE
        if cfg.replay:
            if not path.exists():
                raise _missing(path)
            return json.loads(path.read_text())
        import torch
        import transformers

        # Key order matters: the cache key hashes this dict's JSON.
        return dict(model=cfg.model, revision=model_revision(cfg.model), seed=cfg.seed,
                    batch=cfg.batch_size, limit=cfg.max_new_tokens, samples=cfg.k,
                    temperature=cfg.temperature, top_p=cfg.top_p,
                    transformers=transformers.__version__, torch=torch.__version__,
                    gpu=torch.cuda.get_device_name())

    # ----------------------------------------------------------------- main split
    def build(self, questions: pd.DataFrame, rng: np.random.Generator) -> Bank:
        if self.cfg.synthetic:
            return self._synthetic(questions, rng)
        candidates, key = self._candidates(questions)
        assert self.generator is not None
        initial_inputs = [self.generator.prompt_tokens(conversation(q, SYSTEM)) for q in questions.question]
        branches = self._branches(questions, candidates, key)
        return Bank(candidates, branches, initial_inputs, key)

    def _synthetic(self, questions: pd.DataFrame, rng: np.random.Generator) -> Bank:
        k = self.cfg.k
        candidates = []
        for row in questions.itertuples():
            difficulty = rng.uniform()
            candidates.append([
                dict(answer=row.gold if rng.random() > difficulty / 2 else "999",
                     score=-difficulty, tokens=int(rng.integers(30, 100)), text="")
                for _ in range(k)
            ])
        branches = [
            dict(critique=dict(text="Synthetic critique", input_tokens=80, output_tokens=25),
                 revise=dict(text="#### " + samples[2]["answer"], input_tokens=105, output_tokens=45),
                 rewrite=dict(text="#### " + samples[3]["answer"], input_tokens=80, output_tokens=50))
            for samples in candidates
        ]
        return Bank(candidates, branches, [40] * len(candidates))

    def _candidates(self, questions: pd.DataFrame) -> tuple[list, str]:
        cfg, gen = self.cfg, self.generator
        assert gen is not None and self.settings is not None
        key = hashlib.sha256((questions.to_json() + json.dumps(self.settings) + SYSTEM).encode()).hexdigest()[:16]
        cache = cfg.out / f"candidates_{key}.json"
        if cache.exists():
            candidates = json.loads(cache.read_text())
        elif cfg.replay:
            raise _missing(cache)
        else:
            from tqdm.auto import tqdm

            candidates = []
            for start in tqdm(range(0, len(questions), cfg.batch_size), desc="Candidates"):
                batch = questions.question.iloc[start:start + cfg.batch_size]
                samples, _ = gen.sample([conversation(q, SYSTEM) for q in batch], cfg.seed + start)
                candidates.extend(samples)
            _write_atomic(cache, candidates)
        (cfg.out / SETTINGS_FILE).write_text(json.dumps(self.settings, indent=2))
        if len(candidates) != len(questions) or not all(len(s) == cfg.k for s in candidates):
            raise ValueError(f"{cache} does not match the question set.")
        return candidates, key

    def _actions(self, pairs: list[tuple[str, str]], seed: int) -> list[dict[str, Any]]:
        """Self-Refine (critique, then revision) and Rewrite, all starting from the same draft."""
        gen, prompts = self.generator, self.prompts
        assert gen is not None
        critiques = gen.respond([conversation(q, prompts["critique"], d) for q, d in pairs], seed)
        revisions = gen.respond([conversation(q, prompts["revise"], d, f["text"])
                                 for (q, d), f in zip(pairs, critiques)], seed)
        rewrites = gen.respond([conversation(q, prompts["rewrite"], d) for q, d in pairs], seed)
        return [dict(critique=f, revise=r, rewrite=w) for f, r, w in zip(critiques, revisions, rewrites)]

    def _branches(self, questions: pd.DataFrame, candidates: list, key: str) -> list:
        cfg = self.cfg
        branch_id = hashlib.sha256((key + json.dumps(candidates) + json.dumps(self.prompts)
                                    + "greedy-v1").encode()).hexdigest()[:16]
        folder = cfg.out / f"routing_{branch_id}"
        if cfg.replay and not folder.exists():
            raise _missing(folder)
        folder.mkdir(exist_ok=True)
        from tqdm.auto import tqdm

        branches: list = []
        for start in tqdm(range(0, len(candidates), cfg.batch_size), desc="Feedback and rewrite"):
            file = folder / f"{start:05d}.json"
            if file.exists():
                branches.extend(json.loads(file.read_text(encoding="utf-8")))
                continue
            if cfg.replay:
                raise _missing(file)
            stop = min(start + cfg.batch_size, len(candidates))
            pairs = [(questions.iloc[i].question, candidates[i][0]["text"]) for i in range(start, stop)]
            chunk = self._actions(pairs, cfg.seed + start)
            _write_atomic(file, chunk)
            branches.extend(chunk)
        return branches

    # ----------------------------------------------------------------- P1 extension
    def build_p1(self, p1_questions: pd.DataFrame, base_key: str) -> Bank:
        cfg = self.cfg
        spec = p1_questions.to_json() + json.dumps(
            {"base_key": base_key, "prompts": self.prompts, "extension": "p1-v1"}, sort_keys=True)
        p1_key = hashlib.sha256(spec.encode()).hexdigest()[:16]
        folder = cfg.out / f"p1_transfer_{p1_key}"
        if cfg.replay and not folder.exists():
            raise _missing(folder)
        folder.mkdir(exist_ok=True)
        from tqdm.auto import tqdm

        bank = Bank([], [], [], key=p1_key, extra={"dir": folder})
        for start in tqdm(range(0, len(p1_questions), cfg.batch_size), desc="P1"):
            file = folder / f"{start:05d}.json"
            if file.exists():
                chunk = json.loads(file.read_text(encoding="utf-8"))
            elif cfg.replay:
                raise _missing(file)
            else:
                assert self.generator is not None
                texts = p1_questions["question"].iloc[start:start + cfg.batch_size].tolist()
                seed = cfg.seed + 100_000 + start
                samples, counts = self.generator.sample([conversation(q, SYSTEM) for q in texts],
                                                        seed, score_all=False)
                pairs = [(q, s[0]["text"]) for q, s in zip(texts, samples)]
                chunk = {"bank": samples, "inputs": counts, "branches": self._actions(pairs, seed)}
                _write_atomic(file, chunk)
            bank.candidates.extend(chunk["bank"])
            bank.branches.extend(chunk["branches"])
            bank.initial_inputs.extend(chunk["inputs"])
        if not len(bank.candidates) == len(bank.branches) == len(bank.initial_inputs) == len(p1_questions):
            raise ValueError(f"{folder} does not match the P1 question set.")
        return bank
