from __future__ import annotations

import argparse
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


FEATURES = [
    'priority', 'region', 'team', 'pillar', 'folder', 'estimated_story_points',
    'owner_load', 'dependency_count', 'active_subtasks', 'historical_completion_rate',
    'overdue_ratio', 'quality_risk_score', 'campaign_intensity', 'workload_pressure',
    'blocked_signal', 'owner_gap'
]


def main() -> None:
    parser = argparse.ArgumentParser(description='Run a single model benchmark.')
    parser.add_argument('--dataset-id', required=True)
    parser.add_argument('--dataset-path', required=True)
    parser.add_argument('--train-rows', type=int, required=True)
    parser.add_argument('--model-variant', required=True, choices=['tabpfn-3.5', 'tabpfn-4'])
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
    result = service.run_classification_benchmark(
        dataset_id=args.dataset_id,
        dataset_path=args.dataset_path,
        model_variant=args.model_variant,
        train_rows=args.train_rows,
        target_column=args.target_column,
        feature_columns=FEATURES,
        test_size=args.test_size,
        random_seed=args.seed,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')
    output_path = output_dir / f'single_{args.model_variant}_{args.train_rows}_{timestamp}.json'
    output_path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'result': result, 'output_path': str(output_path)}, indent=2))


if __name__ == '__main__':
    main()