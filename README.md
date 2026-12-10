# Adaptive inference for math word problems

MATH 550 final project.

**Research question.** Can a controller learn when independent resampling or self-feedback is
worth its extra token cost, and does that policy transfer to GSM-Symbolic?

A small instruction model (Qwen2.5-1.5B-Instruct) answers GSM8K-style questions. After seeing
only the question and a first draft, a router chooses one of five actions:

| Action | What it does |
|---|---|
| Accept | keep the first answer |
| SC-3 / SC-5 | majority vote over 3 / 5 independent samples (self-consistency) |
| Self-Refine | one critique call, then one revision call |
| Rewrite | one call that checks the draft and rewrites the solution |

Cost is the total number of input plus output tokens. Every candidate and every action
outcome is generated **once** and cached, so all policies are compared offline on identical
inputs (paired replay).

## Method

1. **Data.** Fit and calibrate on 200 random GSM8K training questions (split in half).
   Test on the GSM8K originals of 100 random GSM-Symbolic templates, and on 3 variants
   of each template. The full study also adds GSM-Symbolic P1 (one extra clause) for 40 shared templates.
2. **Generation bank.** Sample 5 candidates per question (temperature 0.7, top-p 0.9). The
   controller only sees the first candidate's mean log probability, its length, number counts,
   and whether its answer parsed. Self-Refine and Rewrite branch greedily from that same
   first draft.
3. **Learned router.** For each action, one ridge regression predicts the correctness gain over
   Accept and another predicts the extra tokens. A token penalty trades them off, and it is
   chosen on the calibration half so the policy meets a budget: Accept's cost plus 45 / 60 /
   **75** / 90 % of SC-5's extra cost.
4. **Baselines.** Fixed actions; a low-confidence router; a *shuffled* control with the learned
   router's action frequencies but no content; the best *fixed mixture* of two actions at the
   same budget; and a label-aware oracle as an upper bound.
5. **Sequential stopping.** Stop after 1, 3 or 5 samples. A stage-3 model decides whether to go
   from 3 to 5 samples using the first three answers. A stage-1 model, trained on out-of-fold
   stage-3 decisions, decides whether to start sampling at all. It is compared with a one-shot
   router and with an agreement rule (stop at 3 if all three agree).
6. **Uncertainty.** 95 % bootstrap intervals that resample template IDs. Two parsers are
   compared on the same outputs: strict (`#### n` only) and fallback (also accepts an explicit
   final answer line or a boxed number).

## Results (full study, strict parser)

Exact match and mean tokens per question. "Learned" uses the 75 % budget.

| Policy | GSM8K originals | | GSM-Symbolic | |
|---|---|---|---|---|
| | accuracy | tokens | accuracy | tokens |
| Accept | 23.0 % | 259 | 24.0 % | 263 |
| SC-3 | 43.0 % | 775 | 40.3 % | 789 |
| SC-5 | 51.0 % | 1286 | 47.7 % | 1318 |
| Self-Refine | 14.0 % | 1210 | 11.7 % | 1266 |
| Rewrite | 2.0 % | 627 | 4.0 % | 647 |
| **Learned** | **47.0 %** | **904** | **45.7 %** | **861** |
| Low confidence | 49.0 % | 936 | 45.7 % | 996 |
| Shuffled learned | 38.9 % | 935 | 37.1 % | 891 |
| Fixed mixture | 47.0 % | 1030 | 44.0 % | 1053 |

* The learned router beats its shuffled control by about 8 points on both test sets
  (originals +8.1 pp, 95 % CI [3.8, 11.9]; variants +8.6 pp, CI [6.0, 11.4]). So *which*
  question gets extra compute matters, not just how much compute is spent.
* It is not clearly better than a fixed mixture or a low-confidence rule (intervals include 0).
  It is 2–4 points below SC-5 while using 30–35 % fewer tokens.
* Format matters a lot for this model. About half of the first drafts have no parseable
  `####` answer, and most of self-consistency's gain comes from recovering those
  (19–23 % of questions go from invalid to correct with SC-5, while only 4–5 % go from wrong to correct).
* Self-feedback hurts. Self-Refine and Rewrite turn 14–22 % of questions from correct to wrong,
  and 80–94 % of their outputs lack the final-answer marker. So the routers mostly choose
  between Accept and self-consistency.
* On P1, the policies that spend extra compute lose 35–39 points against their matched main
  questions (Accept loses 16). The learned router does not spend more on the harder questions
  (its extra-compute rate changes by −9 points, CI [−25, 6]).

![Accuracy versus tokens for every routing policy](reports/full/routing_accuracy_vs_tokens.png)

The complete tables and figures from this run are in [`reports/full/`](reports/full), with the
P1 tables in [`reports/full/p1/`](reports/full/p1) and the exact generation settings in
[`generation_settings.json`](reports/full/generation_settings.json). File contents are described under [Outputs](#outputs).

## Setup

Python 3.9 or newer. Analysis and the synthetic smoke test only need the core dependencies:

```bash
pip install -e ".[dev]"
```

Real runs also need a CUDA build of PyTorch and the Hugging Face libraries. On Windows with a
recent NVIDIA GPU (e.g. Blackwell):

```powershell
conda create -n math550 python=3.12 -y
conda activate math550
python -m pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[experiment,dev]"
```

The first real run downloads GSM8K, GSM-Symbolic and the model weights.

## Usage

```bash
adaptive-inference --mode synthetic     # fabricated responses, no GPU: checks the whole pipeline
adaptive-inference --mode pilot         # small real run (24 dev questions, 12 templates)
adaptive-inference --mode full          # full study, including the P1 extension
adaptive-inference --mode full --replay # re-analyse cached generations only; no GPU needed
```

`python -m adaptive_inference` works too. Other options: `--results-dir`, `--model`, `--seed`,
`--batch-size`, `--max-new-tokens`, `--no-p1`, `--quiet` (see `--help`).

Generation is checkpointed, so an interrupted run resumes where it stopped. Cache names are
hashes of the questions, prompts and generation settings (including the model revision,
library versions and GPU name), so changing any of them regenerates instead of reusing stale
outputs. The full run took about 75 minutes on an RTX 5070 Ti.

## Outputs

Everything goes to `results/<mode>/`:

| File | Contents |
|---|---|
| `routing_results.csv` | accuracy, tokens (input/output), invalid rate for every policy, split, parser and budget |
| `routing_contrasts.csv` | learned router minus each baseline at the 75 % budget, with 95 % CIs and the oracle |
| `action_mechanisms.csv` | how often each action fixes an invalid or wrong draft, or breaks a correct one |
| `matched_transfer.csv` | GSM-Symbolic variant minus its matched original, under the learned router |
| `question_routes.csv` | the action chosen for every test question |
| `stopping_*.csv` | sequential stopping results, paired differences and agreement diagnostics |
| `p1_transfer_<id>/*.csv` | P1 versus matched main questions (full mode) |
| `*.png` | accuracy-versus-tokens curves, stopping stages, gains by agreement pattern |
| `candidates_<key>.json`, `routing_<id>/`, `p1_transfer_<id>/*.json` | cached model outputs |

## Project layout

```
src/adaptive_inference/
  config.py      settings, actions and budget ratios
  parsing.py     answer extraction (strict and fallback) and majority vote
  data.py        GSM8K / GSM-Symbolic / P1 question sets
  prompts.py     system and action prompts
  generation.py  model loading and batched sampling / greedy generation
  bank.py        cached generation of candidates and action branches
  features.py    per-action answers, token costs and controller features
  routing.py     ridge routers, baselines, oracle, bootstrap, routing evaluation
  transfer.py    P1 transfer evaluation
  stopping.py    sequential stopping
  plots.py       figures
  pipeline.py    end-to-end run
  cli.py         command line interface
tests/           unit tests and an end-to-end synthetic regression test
reports/full/    tables and figures from the full study
```

The project began as a single Jupyter notebook. The package reproduces that notebook's tables
exactly: the synthetic tests compare against tables the notebook wrote, and replaying the cached
full run with `--replay` reproduces every CSV from the original study.

## Limitations

* The oracle sees labels. It shows the headroom in this fixed candidate bank, not an
  achievable policy.
* Token totals are a workload proxy, not elapsed GPU time. Prefill and decoding costs are
  exported separately for that reason.
* The intervals describe template sampling conditional on this generation bank and the
  fitted controller.
* Base responses are sampled once, while feedback and rewriting are greedy. Self-Refine
  uses a single critique and revision round.

## References

* Wang et al. (2023), [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171).
* Madaan et al. (2023), [Self-Refine: Iterative Refinement with Self-Feedback](https://arxiv.org/abs/2303.17651).
* [GSM8K](https://huggingface.co/datasets/openai/gsm8k) and [GSM-Symbolic](https://huggingface.co/datasets/apple/GSM-Symbolic).
