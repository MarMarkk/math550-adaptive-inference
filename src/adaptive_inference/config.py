"""Experiment configuration and fixed constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MODES = ("synthetic", "pilot", "full")

# Actions available to the router, in column order of every action matrix.
ACTIONS = ["Accept", "SC-3", "SC-5", "Self-Refine", "Rewrite"]
# Budget targets: accept-only calibration cost plus this fraction of SC-5's extra cost.
RATIOS = (0.45, 0.60, 0.75, 0.90)
MAIN = 0.75


@dataclass(frozen=True)
class Config:
    """Settings shared by every stage of the experiment.

    ``mode`` selects the scale:
      * ``synthetic``: fabricated questions and responses, no model or GPU (a smoke test).
      * ``pilot``: a small real run.
      * ``full``: the full study, including the GSM-Symbolic P1 transfer extension.

    With ``replay=True`` nothing is generated: every model output must already be cached
    under ``out``. Only the tokenizer is loaded (to count prompt tokens), so no GPU is needed.
    """

    mode: str = "full"
    seed: int = 550
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    k: int = 5
    max_new_tokens: int = 256
    batch_size: int = 8
    temperature: float = 0.7
    top_p: float = 0.9
    results_dir: Path = Path("results")
    replay: bool = False
    p1: bool = True
    p1_groups: int = 40
    p1_per_group: int = 2

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.k != 5:
            raise ValueError("The action set uses SC-3 and SC-5, so k must be 5.")

    @property
    def synthetic(self) -> bool:
        return self.mode == "synthetic"

    @property
    def pilot(self) -> bool:
        return self.mode == "pilot"

    @property
    def out(self) -> Path:
        return Path(self.results_dir) / self.mode

    @property
    def run_p1(self) -> bool:
        """The P1 transfer extension only runs on the full study."""
        return self.p1 and self.mode == "full"
