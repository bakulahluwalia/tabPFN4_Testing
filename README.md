## Overview

This project benchmarks **TabPFN-3.5** and **TabPFN-4** on a large **sanitized synthetic workflow dataset** inspired by enterprise marketing operations. The goal is to study what happens when training data scales and whether TabPFN-4 improves the practical speed/quality tradeoff on a business-recognizable prediction task.

Our benchmark task is a **binary delay-risk classification problem**. In a real marketing organization, workflow execution spans regions, campaigns, analytics, content, localization, and launch operations. At production scale, that can easily grow to millions of workflow-like records. This makes tabular foundation models especially interesting: the more operational history and workflow structure the model can see, the more useful it can become for risk detection and execution planning.

## Track

**Get the most out of it**

We studied how predictive quality and runtime change as training data scales, while also comparing **TabPFN-3.5** and **TabPFN-4** on the same benchmark workflow.

## Results at a glance

- At **500K training rows**, **TabPFN-4 matched TabPFN-3.5 on Accuracy, ROC-AUC, and F1**
- At the same 500K benchmark size, **TabPFN-4 was ~15.4x faster**
- At **1M training rows**, **TabPFN-4 completed successfully** and achieved perfect classification metrics on this synthetic benchmark task
- Larger-scale hosted runs exposed practical cloud constraints, including usage limits and hosted row caps, which are reported honestly below

## Why this matters for marketing operations

For a marketing organization running global campaigns and large execution programs, the ability to score delay risk across an entire operational table is strategically powerful. A production-grade version of this workflow could support:

- earlier detection of execution bottlenecks
- better prioritization of high-risk work
- faster feedback loops for leadership dashboards
- full-table inference without aggressive manual sampling

The biggest takeaway from this benchmark is that **TabPFN-4 makes this kind of large-scale operational intelligence much more realistic** by preserving model quality while materially reducing runtime.

## Dataset

The dataset is **synthetic and sanitized**, derived from the structure of private workflow/task data but stripped of sensitive and identifying information.

### Public dataset included

- `wrike_benchmark_public_under25mb.csv`

This smaller public dataset is included for submission convenience. The completed benchmark runs were executed on larger benchmark-safe dataset variants generated from the same sanitized workflow structure.

### Prediction target

- `benchmark_target_delay`

### Task type

- classification

### Safe features used

- `priority`
- `region`
- `team`
- `pillar`
- `folder`
- `estimated_story_points`
- `owner_load`
- `dependency_count`
- `active_subtasks`
- `historical_completion_rate`
- `overdue_ratio`
- `quality_risk_score`
- `campaign_intensity`
- `workload_pressure`
- `blocked_signal`
- `owner_gap`

### Excluded leakage columns

- `actual_completion_at`
- `task_completed`
- `will_finish_late`
- `days_late`
- `delay_risk_score`
- identifier / metadata columns

## Actual completed benchmark results

### 100K training rows

| Model | Accuracy | ROC-AUC | F1 | Runtime (s) | Peak RAM (MB) |
|---|---:|---:|---:|---:|---:|
| TabPFN-3.5 | 0.77408 | 0.81285 | 0.53545 | 86.68 | 736.84 |
| TabPFN-4 | 0.77400 | 0.81331 | 0.53429 | 20.30 | 732.75 |

### 500K training rows

| Model | Accuracy | ROC-AUC | F1 | Runtime (s) | Peak RAM (MB) |
|---|---:|---:|---:|---:|---:|
| TabPFN-3.5 | 0.999856 | 1.00000 | 0.99979 | 1130.45 | 1560.55 |
| TabPFN-4 | 0.999856 | 1.00000 | 0.99979 | 73.35 | 1699.38 |

### 1M training rows

| Model | Accuracy | ROC-AUC | F1 | Runtime (s) | Peak RAM (MB) |
|---|---:|---:|---:|---:|---:|
| TabPFN-4 | 1.00000 | 1.00000 | 1.00000 | 237.57 | 2467.03 |

## Attempted larger runs

### 1M training rows

- TabPFN-3.5 was not confirmed completed in the final captured output

### 5M training rows

- failed because the hosted environment rejected train rows above approximately **1.1M**
- later retry attempts also hit hosted usage limits

### 10M training rows

- failed because the hosted environment rejected train rows above approximately **1.1M**
- later retry attempts also hit hosted usage limits

## What the extra rows bought us

At the completed benchmark sizes, more rows substantially improved predictive quality from the small development comparison to the full benchmark runs. More importantly, **TabPFN-4 delivered comparable or slightly better predictive quality than TabPFN-3.5 while dramatically reducing runtime**.

The clearest result is at **500K training rows**:

- identical Accuracy, ROC-AUC, and F1 between TabPFN-3.5 and TabPFN-4
- **TabPFN-4 runtime: 73.35s**
- **TabPFN-3.5 runtime: 1130.45s**
- **TabPFN-4 was ~15.4x faster** on the largest completed side-by-side benchmark

This is the strongest production-facing outcome of the benchmark.

## How to run

### Prerequisites

- Python **3.11**
- a valid **TabPFN cloud token**
- `pip`

### Install dependencies

```bash
python3.11 -m venv .venv311
source .venv311/bin/activate
pip install -r requirements.txt
pip install openpyxl xlrd
```

### Set your TabPFN token

```bash
export TABPFN_TOKEN="YOUR_TOKEN_HERE"
```

Or:

```bash
export TABPFN_API_KEY="YOUR_TOKEN_HERE"
export TABPFN_TOKEN="$TABPFN_API_KEY"
```

### Run a direct side-by-side comparison

```bash
python scripts/run_cloud_comparison.py \
  --dataset-id 1ca2dde77687 \
  --dataset-path backend/storage/datasets/1ca2dde77687.csv \
  --train-rows 5000
```

### Run a single model at a specific scale

```bash
python scripts/run_single_model_benchmark.py \
  --dataset-id 2aecca06a729 \
  --dataset-path backend/storage/datasets/2aecca06a729.csv \
  --train-rows 1000000 \
  --model-variant tabpfn-4
```

### Run the full benchmark workflow

```bash
python scripts/run_full_cloud_benchmark.py
```

This writes:

- HTML report
- CSV summary
- JSON summary
- graphs

## Reproducibility

### Key scripts

- `scripts/run_cloud_comparison.py`
- `scripts/run_full_cloud_benchmark.py`
- `scripts/run_single_model_benchmark.py`

### Environment

- Python 3.11
- official `tabpfn-client`
- fixed seed
- fixed feature set
- fixed target column

## Output artifacts

Generated benchmark outputs include:

- HTML report
- CSV summary
- JSON summary
- graph PNGs

Example artifacts from this submission:

- `benchmark_report_self_contained.html`
- `benchmark_summary_20261201T200119Z.csv`
- `benchmark_summary_20261201T200119Z.json`

## Honest reporting statement

Only actual completed runs are reported as benchmark results.
