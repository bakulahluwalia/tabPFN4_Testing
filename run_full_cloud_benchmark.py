from __future__ import annotations

import csv
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.benchmark_service import BenchmarkService
from backend.services.persistence_service import PersistenceService


DATASETS = [
    ('wrike_benchmark_safe_train_100000.csv', 100_000),
    ('wrike_benchmark_safe_train_500000.csv', 500_000),
    ('wrike_benchmark_safe_train_1000000.csv', 1_000_000),
    ('wrike_benchmark_safe_train_5000000.csv', 5_000_000),
    ('wrike_benchmark_safe_train_10000000.csv', 10_000_000),
]

FEATURES = [
    'priority', 'region', 'team', 'pillar', 'folder', 'estimated_story_points',
    'owner_load', 'dependency_count', 'active_subtasks', 'historical_completion_rate',
    'overdue_ratio', 'quality_risk_score', 'campaign_intensity', 'workload_pressure',
    'blocked_signal', 'owner_gap'
]


def plot_metric(results: list[dict], metric: str, output_path: Path) -> None:
    grouped = {'tabpfn-3.5': [], 'tabpfn-4': []}
    for row in results:
        grouped[row['model_variant']].append((row['train_rows'], row[metric]))

    plt.figure(figsize=(8, 5))
    for variant, points in grouped.items():
        points = sorted(points, key=lambda item: item[0])
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        plt.plot(xs, ys, marker='o', label=variant)
    plt.xlabel('Training rows')
    plt.ylabel(metric)
    plt.title(f'{metric} by dataset size')
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main() -> None:
    token = os.getenv('TABPFN_TOKEN') or os.getenv('TABPFN_API_KEY')
    if not token:
        raise RuntimeError('Missing TABPFN_TOKEN or TABPFN_API_KEY')

    persistence = PersistenceService()
    benchmark_service = BenchmarkService(persistence)
    output_dir = PROJECT_ROOT / 'backend' / 'storage' / 'results' / 'benchmark_runs'
    output_dir.mkdir(parents=True, exist_ok=True)

    aggregate_rows: list[dict] = []
    timestamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')

    datasets = {dataset['name']: dataset for dataset in persistence.list_datasets()}

    for dataset_name, train_rows in DATASETS:
        if dataset_name not in datasets:
            candidate_path = PROJECT_ROOT / 'backend' / 'storage' / 'results' / 'generated_datasets_benchmark_safe' / dataset_name
            if candidate_path.exists():
                from backend.services.dataset_service import DatasetService
                dataset_service = DatasetService(persistence)
                registration = dataset_service.register_uploaded_file(candidate_path)
                datasets[dataset_name] = registration['dataset']
            else:
                print(f'Skipping {dataset_name}: not registered and file missing')
                continue

        dataset = datasets[dataset_name]
        print(f'Running comparison for {dataset_name} ({train_rows:,} rows)')
        try:
            result = benchmark_service.run_model_comparison(
                dataset_id=dataset['id'],
                dataset_path=dataset['path'],
                train_rows=train_rows,
                target_column='benchmark_target_delay',
                feature_columns=FEATURES,
                excluded_columns=[],
                test_size=0.2,
                random_seed=42,
            )

            json_path = output_dir / f'{dataset["id"]}_{train_rows}_{timestamp}.json'
            json_path.write_text(json.dumps(result, indent=2), encoding='utf-8')

            for row in result['results']:
                aggregate_rows.append(
                    {
                        'dataset_name': dataset_name,
                        'dataset_id': dataset['id'],
                        'train_rows': train_rows,
                        'model_variant': row['model_variant'],
                        'accuracy': row['accuracy'],
                        'roc_auc': row['roc_auc'],
                        'f1_score': row['f1_score'],
                        'runtime_seconds': row['runtime_seconds'],
                        'peak_ram_mb': row['peak_ram_mb'],
                        'status': row['status'],
                    }
                )
        except Exception as error:
            for variant in ['tabpfn-3.5', 'tabpfn-4']:
                aggregate_rows.append(
                    {
                        'dataset_name': dataset_name,
                        'dataset_id': dataset['id'],
                        'train_rows': train_rows,
                        'model_variant': variant,
                        'accuracy': None,
                        'roc_auc': None,
                        'f1_score': None,
                        'runtime_seconds': None,
                        'peak_ram_mb': None,
                        'status': f'failed: {error}',
                    }
                )

    summary_csv = output_dir / f'benchmark_summary_{timestamp}.csv'
    with summary_csv.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregate_rows[0].keys()))
        writer.writeheader()
        writer.writerows(aggregate_rows)

    summary_json = output_dir / f'benchmark_summary_{timestamp}.json'
    summary_json.write_text(json.dumps(aggregate_rows, indent=2), encoding='utf-8')

    completed_rows = [row for row in aggregate_rows if row['status'] == 'completed']
    if completed_rows:
        plot_metric(completed_rows, 'roc_auc', output_dir / f'roc_auc_{timestamp}.png')
        plot_metric(completed_rows, 'f1_score', output_dir / f'f1_score_{timestamp}.png')
        plot_metric(completed_rows, 'runtime_seconds', output_dir / f'runtime_{timestamp}.png')

    html_path = output_dir / f'benchmark_report_{timestamp}.html'
    html_rows = ''.join(
        f"<tr><td>{row['dataset_name']}</td><td>{row['train_rows']}</td><td>{row['model_variant']}</td><td>{row['accuracy'] if row['accuracy'] is not None else '—'}</td><td>{row['roc_auc'] if row['roc_auc'] is not None else '—'}</td><td>{row['f1_score'] if row['f1_score'] is not None else '—'}</td><td>{row['runtime_seconds'] if row['runtime_seconds'] is not None else '—'}</td><td>{row['peak_ram_mb'] if row['peak_ram_mb'] is not None else '—'}</td><td>{row['status']}</td></tr>"
        for row in aggregate_rows
    )
    html = f"""
    <html><head><title>TabPFN Benchmark Report</title><style>
    body {{ font-family: Arial, sans-serif; margin: 24px; color: #0f172a; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 20px; }}
    th, td {{ border: 1px solid #cbd5e1; padding: 8px; text-align: left; }}
    th {{ background: #e2e8f0; }}
    h1, h2 {{ color: #111827; }}
    .note {{ color: #475569; }}
    img {{ max-width: 900px; display: block; margin: 16px 0; }}
    </style></head><body>
    <h1>TabPFN 3.5 vs 4 Benchmark Report</h1>
    <p class='note'>Generated at {timestamp}. Results are based only on actual completed runs; failures are reported explicitly.</p>
    <table>
      <thead><tr><th>Dataset</th><th>Train Rows</th><th>Model</th><th>Accuracy</th><th>ROC-AUC</th><th>F1</th><th>Runtime (s)</th><th>Peak RAM (MB)</th><th>Status</th></tr></thead>
      <tbody>{html_rows}</tbody>
    </table>
    <h2>Charts</h2>
    <p class='note'>Charts are included only when completed runs exist.</p>
    <img src='roc_auc_{timestamp}.png' alt='ROC-AUC chart' />
    <img src='f1_score_{timestamp}.png' alt='F1 chart' />
    <img src='runtime_{timestamp}.png' alt='Runtime chart' />
    </body></html>
    """
    html_path.write_text(html, encoding='utf-8')

    print(json.dumps({
        'summary_csv': str(summary_csv),
        'summary_json': str(summary_json),
        'html_report': str(html_path),
        'rows': aggregate_rows,
    }, indent=2))


if __name__ == '__main__':
    main()