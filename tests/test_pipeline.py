"""End-to-end regression test in synthetic mode (no model, no GPU).

The fixtures were written by the original notebook with SMOKE=True, so this checks that the
packaged pipeline reproduces the notebook's tables exactly.
"""

from pathlib import Path

import pandas as pd
import pytest

from adaptive_inference.cli import main

FIXTURES = Path(__file__).parent / "fixtures" / "synthetic"


@pytest.fixture(scope="module")
def synthetic_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("results")
    main(["--mode", "synthetic", "--results-dir", str(root), "--quiet"])
    return root / "synthetic"


@pytest.mark.parametrize("name", sorted(p.name for p in FIXTURES.glob("*.csv")))
def test_tables_match_the_notebook(synthetic_run, name):
    expected = pd.read_csv(FIXTURES / name)
    actual = pd.read_csv(synthetic_run / name)
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-12, atol=1e-12)


def test_figures_are_written(synthetic_run):
    for name in ["routing_accuracy_vs_tokens", "stopping_accuracy_vs_tokens",
                 "stopping_stage_distribution", "stopping_gain_by_agreement"]:
        assert (synthetic_run / f"{name}.png").stat().st_size > 0


def test_replay_without_cache_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="--replay"):
        main(["--mode", "pilot", "--replay", "--results-dir", str(tmp_path), "--quiet"])
