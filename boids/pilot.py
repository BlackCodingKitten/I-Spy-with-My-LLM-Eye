"""Execute one complete Boids observation per step with optional offline vLLM."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import traceback

from boids import BoidsModel, BoidsParameters


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def append_jsonl(path: Path, value: dict) -> None:
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n')


def run(args: argparse.Namespace) -> Path:
    parameters = BoidsParameters(
        population_size=args.agents,
        width=args.width,
        height=args.height,
        speed=args.speed,
        seed=args.seed,
    )
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
         raise FileExistsError(f'{out} is not empty: choose a new output directory')
    out.mkdir(parents=True, exist_ok=True)

    model = BoidsModel(parameters)
    # Important: ground_truth is saved separately and never supplied to observe().
    write_json(out / 'ground_truth_PRIVATE.json', model.ground_truth())
    write_json(out / 'run_metadata.json', {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'llm_model': None if args.simulate_only else args.model,
        'mode': 'simulation_only' if args.simulate_only else 'vllm_offline',
        'planned_steps': args.steps,
        'planned_snapshots': args.steps + 1,
        'all_agents_per_step': True,
        'numerical_rounding_decimals': 4,
        'statistical_validation': 'not_in_this_pilot',
    })

    listener = None
    previous = None
    if not args.simulate_only:
        from listener import SilentListener
        listener = SilentListener(
            model_name=args.model,
            max_model_len=args.max_model_len,
            max_output_tokens=args.max_output_tokens,
            gpu_memory_utilization=args.gpu_memory_utilization,
            seed=args.seed,
        )

    monitor_path = out / 'monitor.csv'
    monitor_fields = ['step', 'agent_count', 'mean_neighbors', 'global_alignment',
                      'input_tokens', 'output_tokens', 'latency_seconds', 'finish_reason', 'rule_count', 'status']
    with monitor_path.open('w', newline='', encoding='utf-8') as monitor_file:
        writer = csv.DictWriter(monitor_file, fieldnames=monitor_fields)
        writer.writeheader()
        for step in range(args.steps + 1):
            if step:
                model.step()
            snapshot = model.snapshot()
            if len(snapshot['agents']) != args.agents:
                raise AssertionError('Snapshot does not contain every agent')
            append_jsonl(out / 'snapshots.jsonl', snapshot)
            metrics = snapshot['system_metrics']
            row = {
                'step': step,
                'agent_count': len(snapshot['agents']),
                'mean_neighbors': metrics['mean_neighbors'],
                'global_alignment': metrics['global_alignment'],
                'input_tokens': '', 'output_tokens': '', 'latency_seconds': '',
                'finish_reason': '', 'rule_count': '',
                'status': 'snapshot_saved',
            }
            if listener is not None:
                try:
                    result, raw, usage = listener.observe(snapshot, previous)
                except Exception as exc:
                    row['status'] = 'inference_error'
                    error_details = {
                        'step': step, 'error': repr(exc),
                        'traceback': traceback.format_exc(),
                    }
                    if listener.last_raw_text is not None:
                        # Preserve complete OR incomplete generations for diagnostics.
                        append_jsonl(out / 'raw_generations.jsonl', {
                            'step': step,
                            'status': 'validation_error',
                            'raw': listener.last_raw_text,
                            'usage': listener.last_usage,
                        })
                        error_details['usage'] = listener.last_usage
                        if listener.last_usage:
                            row.update(listener.last_usage)
                    append_jsonl(out / 'errors.jsonl', error_details)
                    writer.writerow({key: row.get(key, '') for key in monitor_fields})
                    monitor_file.flush()
                    print(f'Step {step}: {exc}', flush=True)
                    raise
                previous = result
                record = {'step': step, **result.model_dump(), 'usage': usage}
                append_jsonl(out / 'hypotheses_history.jsonl', record)
                write_json(out / 'hypotheses_current.json', result.model_dump())
                append_jsonl(out / 'raw_generations.jsonl', {'step': step, 'raw': raw})
                row.update(usage)
                row['rule_count'] = len(result.rules)
                row['status'] = result.decision
            writer.writerow({key: row.get(key, '') for key in monitor_fields})
            monitor_file.flush()
            print(f"Step {step}/{args.steps}: {args.agents} agents, "
                  f"mean_neighbors={metrics['mean_neighbors']}, "
                  f"status={row['status']}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description='I Spy with My LLM Eye: Boids / Qwen3.5 pilot')
    parser.add_argument('--model', default='Qwen/Qwen3.5-0.8B')
    parser.add_argument('--agents', type=int, default=10)
    parser.add_argument('--steps', type=int, default=4,
                        help='Additional steps after the initial step 0 snapshot')
    parser.add_argument('--width', type=float, default=40.0)
    parser.add_argument('--height', type=float, default=40.0)
    parser.add_argument('--speed', type=float, default=2.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-model-len', type=int, default=4096)
    parser.add_argument('--max-output-tokens', type=int, default=1024)
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.78)
    parser.add_argument('--output-dir', default='runs/boids_qwen_pilot')
    parser.add_argument('--simulate-only', action='store_true',
                        help='Test snapshots without loading vLLM')
    args = parser.parse_args()
    if args.steps < 0:
        parser.error('--steps must be >= 0')
    folder = run(args)
    print('Saved to:', folder.resolve())


if __name__ == '__main__':
    main()
