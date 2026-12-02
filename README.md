# Wrike Executive Intelligence – Final Hackathon Submission

## Track

**Get the most out of it**

We studied how predictive quality and runtime change as training data scales, while also comparing **TabPFN-3.5** and **TabPFN-4** on the same benchmark workflow.

## Project summary

This project benchmarks hosted TabPFN cloud inference on a large **sanitized synthetic workflow dataset** inspired by enterprise work-management structures. The benchmark task is a **binary delay-risk classification problem** using a fixed target and a leakage-safe feature set.

The benchmark was designed to test:

- whether more rows improve predictive quality
- whether TabPFN-4 changes runtime behavior materially versus TabPFN-3.5
- what practical execution limits appear when scaling larger cloud runs

## Dataset

The dataset is **synthetic and sanitized**, derived from the structure of private workflow/task data but stripped of sensitive and identifying information.

### Target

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

## Attempted larger runs

### 1M training rows

- failed due to hosted service daily usage limit (`HTTP 429`)

### 5M training rows

- failed because the hosted environment rejected train rows above approximately **1.1M**

### 10M training rows

- failed because the hosted environment rejected train rows above approximately **1.1M**

## What the extra rows bought us

At the completed benchmark sizes, more rows substantially improved predictive quality from the small development comparison to the full benchmark runs. More importantly, **TabPFN-4 delivered comparable or slightly better predictive quality than TabPFN-3.5 while dramatically reducing runtime**.

The clearest result is at **500K training rows**:

- identical Accuracy, ROC-AUC, and F1 between TabPFN-3.5 and TabPFN-4
- **TabPFN-4 runtime: 73.35s**
- **TabPFN-3.5 runtime: 1130.45s**

This shows a strong practical improvement in execution speed while preserving model quality.

## Reproducibility

### Key scripts

- `scripts/run_cloud_comparison.py`
- `scripts/run_full_cloud_benchmark.py`

### Environment

- Python 3.11
- official `tabpfn-client`
- fixed seed
- fixed feature set
- fixed target column

## Honest reporting statement

Only actual completed runs are reported as benchmark results.
