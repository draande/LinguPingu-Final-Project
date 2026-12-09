# LinguPingu

A small BERT-style scorer picks which HotpotQA sentences stay in a frozen Qwen's KV cache under a budget. We compare two scorers (SUP, LOO) with full cache, no context, random, oracle, TF-IDF, SnapKV-style and H2O-style baselines.

More detail: [docs/draft_1.md](docs/draft_1.md) (write-up), [docs/figure_1.svg](docs/figure_1.svg) (pipeline), [docs/scripts_detailed.md](docs/scripts_detailed.md) (script contracts).

## 1. Setup (once)

Run every command from the project folder.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q          # expect: 5 passed
```

A conda environment works too: install the same requirements and use its `python` instead of `.venv/bin/python`. The first run downloads HotpotQA and the models, so it needs internet.

Optional: `export LINGUPINGU_DTYPE=float16` runs Qwen faster but makes results noisier. The default is `float32`.

## 2. Run everything

```bash
.venv/bin/python run_pipeline.py --size trial     # minutes: checks the code works
.venv/bin/python run_pipeline.py --size fit       # about 2-3 h on a laptop
```

| Flag | Meaning |
|---|---|
| `--size trial/fit/laptop/full` | How much data and training. Presets are in the `SIZES` table in `run_pipeline.py`. |
| `--from K` | Start at stage K (use this to resume after a stop or crash). |
| `--only K` | Run only stage K. |
| `--generator NAME` | Use another Qwen model, e.g. `Qwen/Qwen2.5-1.5B-Instruct`. |

When the log ends with `ALL DONE`, open `results/summary.md`.

## 3. Run one script by hand

Each stage is its own script. Run them in order, from the `scripts` folder:

```bash
cd scripts
../.venv/bin/python 01_prepare_data.py
```

Stages need the earlier stages' files, so run them in numerical order (3 and 4 can be in either order).

| # | Script | What it does | Parameters (default) | Needs / writes |
|---|---|---|---|---|
| 1 | `01_prepare_data.py` | Downloads HotpotQA and writes train/dev/test splits. | `--n-train` (300), `--n-dev` (60), `--n-test` (30), `--seed` (0), `--generator` | writes `data/processed/*.jsonl` |
| 2 | `02_full_cache_run.py` | Qwen with full context vs no context. A sanity check. | `--split` (dev), `--n` (20), `--max-new` (16), `--generator` | needs 1; writes `results/dev_full.json` |
| 3 | `03_loo_labels.py` | Builds the LOO answer key (Qwen with each sentence removed). Slowest; resumable. | `--n-train` (40), `--n-dev` (15), `--chunk` (8), `--nll-max` (15.0), `--generator` | needs 1; writes `data/loo_labels/*.jsonl` |
| 4 | `04_train_sup.py` | Trains the SUP scorer on HotpotQA's supporting-fact labels. | `--epochs` (3), `--bs` (32), `--lr` (1e-4), `--seed` (0), `--limit` (0 = all), `--patience` (2), `--base` | needs 1; writes `checkpoints/sup/seed<k>.pt` |
| 5 | `05_train_loo.py` | Trains the LOO scorer to rank sentences by their LOO effect. | `--epochs` (8), `--ex-per-step` (4), `--lr` (1e-4), `--seed` (0), `--loss` (listnet or mse), `--temp` (1.0), `--patience` (3), `--base` | needs 3; writes `checkpoints/loo/seed<k>.pt` |
| 6 | `06_check_scorers.py` | Checks both scorers beat random before the main run. | `--split` (test), `--strict` (fail if they don't) | needs 4, 5 |
| 7 | `07_main_sweep.py` | Main comparison: all methods at each budget. Resumable. | `--n-test` (30), `--budgets` (0.1 0.3 0.5), `--methods` (all nine), `--max-new` (16), `--seed` (0), `--generator`, `--out` | needs 1, 4, 5; writes `results/main_sweep.jsonl` |
| 8 | `08_profile_cost.py` | Times each method and measures cache size. | `--n` (8), `--warmup` (2), `--budget` (0.3), `--max-new` (16), `--generator` | needs 1, 4, 5; writes `results/profile.json` |
| 9 | `09_analyze.py` | Makes the tables and plots. | `--src` (`results/main_sweep.jsonl`) | needs 7; writes `results/summary.md`, `results/figures/` |

Example of a small manual run:

```bash
cd scripts
../.venv/bin/python 01_prepare_data.py --n-train 300 --n-dev 60 --n-test 30
../.venv/bin/python 02_full_cache_run.py --n 10
../.venv/bin/python 03_loo_labels.py --n-train 20 --n-dev 6
../.venv/bin/python 04_train_sup.py --epochs 3
../.venv/bin/python 05_train_loo.py --epochs 8
../.venv/bin/python 06_check_scorers.py
../.venv/bin/python 07_main_sweep.py --n-test 30 --budgets 0.1 0.3 0.5
../.venv/bin/python 08_profile_cost.py --n 5
../.venv/bin/python 09_analyze.py
```

`common.py` holds the shared helpers (prompts, cache pruning, decoding, metrics, baselines, the scorer model). It is not run directly.

## 4. Things to know

- LOO labels (stage 3) take about 3 minutes per question on an M-series laptop in float32. The `fit` preset labels only 26 questions, so the LOO scorer will be weak.
- `--limit` in stage 4 saves to the same checkpoint name as a full run, so rename the checkpoint before running both.
- Qwen2.5-0.5B often answers "Yes" to non-yes/no questions, so full-context EM is low. A larger `--generator` helps.
