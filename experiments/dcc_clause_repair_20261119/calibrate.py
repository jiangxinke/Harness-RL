"""Measure one train-only 8 x 8 native rollout batch without an optimizer update."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
from pathlib import Path
import random
import statistics
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--endpoints', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'declaration.json').exists():
        raise FileExistsError('Choose a fresh calibration output; previous rollouts cannot be silently replaced')
    sys.path.insert(0, str(Path(__file__).parents[1] / 'dcc_20261104'))
    from mixing import dataset_metrics, sample_questions
    from serving import load_endpoints, route_row
    from train_lora import episode, group_advantages, init_worker, read_rows

    cfg = json.loads(args.config.read_text())
    endpoints = load_endpoints(args.endpoints, '', None)
    rows = read_rows(cfg['data_path'])
    # The preparation command independently excludes validation/test identities,
    # groups and byte-identical documents. Never collect calibration on a split
    # other than the original training split, even with a hand-written config.
    if any(row.get('metadata', {}).get('benchmark_task', {}).get('benchmark') != 'clause'
           or row['metadata']['benchmark_task'].get('split') != 'train' for row in rows):
        raise ValueError('calibration requires only original CLAUSE training rows')
    chosen = sample_questions(rows, random.Random(cfg['seed']), 0)
    local = args.output / 'compute'
    local.mkdir()
    os.environ['SP_TRAINING_LOCAL_ROOT'] = str(local)
    declaration = {
        'purpose': 'Train-only rollout/reward/completion calibration; no optimizer, no benchmark score',
        'optimizer_updates': 0, 'questions': 8, 'trajectories_per_question': 8,
        'training_task_ids': [rows[i]['metadata']['benchmark_task']['id'] for i in chosen],
        'configuration': cfg, 'endpoints': endpoints,
        'harness_revision': os.environ.get('SP_HARNESS_REVISION'),
        'native_flags': {k: v for k, v in os.environ.items() if k.startswith('SP_CLAUSE_')},
        'infrastructure_retry_policy': 'record failure, never resample this diagnostic',
    }
    (args.output / 'declaration.json').write_text(json.dumps(declaration, indent=2) + '\n')
    jobs = [
        (route_row(rows[chosen[i // 8]], endpoints[i % len(endpoints)]['server'], local, str(args.config)),
         i, 0, endpoints[i % len(endpoints)]['server'], None, cfg['hf_checkpoint'])
        for i in range(64)
    ]
    episodes, failures = {}, {}
    begun = time.monotonic()

    def progress():
        data = {
            'phase': 'calibrating', 'returned': len(episodes) + len(failures),
            'native_rollouts': len(episodes), 'infrastructure_failures': len(failures),
            'expected': 64, 'optimizer_updates': 0,
            'elapsed_seconds': time.monotonic() - begun,
            'datasets': dataset_metrics(list(episodes.values())),
        }
        temporary = args.output / 'progress.json.writing'
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
        temporary.replace(args.output / 'progress.json')
        print(json.dumps(data, allow_nan=False), flush=True)
        return data

    progress()
    context = multiprocessing.get_context('spawn')
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers, mp_context=context,
        initializer=init_worker, initargs=(str(args.config),),
    ) as pool:
        pending = {pool.submit(episode, job): job[1] for job in jobs}
        for future in concurrent.futures.as_completed(pending):
            index = pending[future]
            try:
                value = future.result()
            except Exception as exc:
                failures[index] = {'type': type(exc).__name__, 'detail': str(exc)[:1000]}
            else:
                episodes[index] = value
                import torch

                torch.save(value, args.output / f'episode-{index:02d}.pt')
            progress()
    report = progress()
    report['phase'] = 'complete'
    report['status'] = 'needs_diagnosis' if failures else 'calibration_complete'
    report['infrastructure_errors'] = failures
    if not failures:
        advantages = group_advantages([episodes[i]['reward'] for i in range(64)])
        report['nonzero_advantage_rate'] = sum(abs(a) > 1e-8 for a in advantages) / 64
        report['reward_mean'] = statistics.mean(e['reward'] for e in episodes.values())
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    (args.output / 'CALIBRATION_COMPLETE').write_text(report['status'] + '\n')


if __name__ == '__main__':
    main()
