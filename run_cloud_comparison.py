from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.benchmark_service import BenchmarkService
from backend.services.persistence_service import PersistenceService


DEFAULT_FEATURES = [
    'priority',
    'region',
    'team',
    'pillar',
    'folder',
    'estimated_story_points',
    'owner_load',
    'dependency_count',
    'active_subtasks',
    'historical_completion_rate',
    'overdue_ratio',
    'quality_risk_score',
    'campaign_intensity',
    'workload_pressure',
    'blocked_signal',
    'owner_gap',
]


def main() -> None:
    parser = argparse.ArgumentParser(description='Run a direct cloud comparison for TabPFN-3.5 vs TabPFN-4.')
    parser.add_argument('--dataset-id', required=True)
    parser.add_argument('--dataset-path', required=True)
    parser.add_argument('--train-rows', type=int, default=5000)
    parser.add_argument('--target-column', default='benchmark_target_delay')
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', default=str(PROJECT_ROOT / 'backend' / 'storage' / 'results' / 'manual_runs'))
    args = parser.parse_args()

    token = os.getenv('TABPFN_TOKEN') or os.getenv('TABPFN_API_KEY')
    if not token:
        raise RuntimeError('Missing TABPFN_TOKEN or TABPFN_API_KEY')

    persistence = PersistenceService()
    service = BenchmarkService(persistence)

    result = service.run_model_comparison(
        dataset_id=args.dataset_id,
        dataset_path=args.dataset_path,
        train_rows=args.train_rows,
        target_column=args.target_column,
        feature_columns=DEFAULT_FEATURES,
        excluded_columns=[],
        test_size=args.test_size,
        random_seed=args.seed,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')
    json_path = output_dir / f'comparison_{args.dataset_id}_{args.train_rows}_{timestamp}.json'
    csv_path = output_dir / f'comparison_{args.dataset_id}_{args.train_rows}_{timestamp}.csv'

    json_path.write_text(json.dumps(result, indent=2), encoding='utf-8')

    with csv_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['dataset_id', 'train_rows', 'model_variant', 'accuracy', 'roc_auc', 'f1_score', 'runtime_seconds', 'peak_ram_mb', 'status'])
        writer.writeheader()
        for row in result['results']:
            writer.writerow(
                {
                    'dataset_id': result['dataset_id'],
                    'train_rows': result['train_rows'],
                    'model_variant': row['model_variant'],
                    'accuracy': row['accuracy'],
                    'roc_auc': row['roc_auc'],
                    'f1_score': row['f1_score'],
                    'runtime_seconds': row['runtime_seconds'],
                    'peak_ram_mb': row['peak_ram_mb'],
                    'status': row['status'],
                }
            )

    print(json.dumps({'result': result, 'json_path': str(json_path), 'csv_path': str(csv_path)}, indent=2))


if __name__ == '__main__':
    main()