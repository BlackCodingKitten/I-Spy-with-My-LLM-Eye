"""Run Mesa Boids, record every agent at every step, query local offline vLLM."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import traceback

from boids import BoidsModel, BoidsParameters
from evidence import EvidenceLedger


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def append_jsonl(path: Path, value: dict) -> None:
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n')


def run(args: argparse.Namespace) -> Path:
    parameters = BoidsParameters(
        population_size=args.agents, width=args.width, height=args.height,
        speed=args.speed, seed=args.seed,
    )
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'{out} is not empty: choose a new output directory')
    out.mkdir(parents=True, exist_ok=True)

    model = BoidsModel(parameters)
    # Private ground truth is NEVER supplied to the Silent Listener.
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
        'thinking': getattr(args, 'thinking', False),
        'reasoning_tokens': getattr(args, 'reasoning_tokens', 256),
        'max_model_len': args.max_model_len,
        'max_output_tokens': args.max_output_tokens,
        'prompt_format': args.prompt_format,
        'evidence_memory': 'cumulative_observation_only_v5',
        'confidence_validation': 'logged_without_modifying_model_values',
        'seed': args.seed,
        'population_size': args.agents,
    })

    listener = None
    hypotheses = None
    if not args.simulate_only:
        from listener import SilentListener
        listener = SilentListener(
            model_name=args.model, max_model_len=args.max_model_len,
            max_output_tokens=args.max_output_tokens,
            gpu_memory_utilization=args.gpu_memory_utilization, seed=args.seed,
            thinking=getattr(args, 'thinking', False),
            reasoning_tokens=getattr(args, 'reasoning_tokens', 256),
            prompt_format=args.prompt_format,
        )

    previous_snapshot = None
    evidence_ledger = EvidenceLedger()
    monitor_fields = ['step', 'agent_count', 'mean_neighbors', 'global_alignment',
                      'input_tokens', 'output_tokens', 'latency_seconds',
                      'finish_reason', 'attempt', 'verbose_baseline_tokens',
                      'saved_input_tokens', 'prompt_format', 'rule_count', 'status',
                      'reported_global_confidence', 'confidence_quality',
                      'evidence_transitions', 'evidence_agent_transitions',
                      'evidence_overhead_tokens', 'no_evidence_baseline_tokens']
    with (out / 'monitor.csv').open('w', newline='', encoding='utf-8') as monitor_file:
        writer = csv.DictWriter(monitor_file, fieldnames=monitor_fields)
        writer.writeheader()
        for step in range(args.steps + 1):
            if step:
                model.step()
            snapshot = model.snapshot()
            if len(snapshot['agents']) != args.agents:
                raise AssertionError('Snapshot does not contain every agent')
            append_jsonl(out / 'snapshots.jsonl', snapshot)
            # Cumulative descriptive evidence is computed ONLY from public
            # snapshots. The full history remains separately on disk.
            evidence_ledger.update(snapshot, previous_snapshot)
            evidence_full = evidence_ledger.to_disk_dict()
            evidence_summary = evidence_ledger.to_prompt_dict()
            write_json(out / 'evidence_current.json', evidence_full)
            append_jsonl(out / 'evidence_history.jsonl',
                         {'step': step, **evidence_full})
            metrics = snapshot['system_metrics']
            row = {
                'step': step, 'agent_count': len(snapshot['agents']),
                'mean_neighbors': metrics['mean_neighbors'],
                'global_alignment': metrics['global_alignment'],
                'input_tokens': '', 'output_tokens': '', 'latency_seconds': '',
                'finish_reason': '', 'attempt': '', 'rule_count': '',
                'status': 'snapshot_saved',
                'evidence_transitions': evidence_ledger.transitions_observed,
                'evidence_agent_transitions': evidence_ledger.agent_transitions_observed,
            }
            if listener is not None:
                try:
                    result, raw, usage = listener.observe(
                        snapshot, hypotheses, previous_snapshot,
                        evidence=evidence_summary,
                    )
                except Exception as exc:
                    row['status'] = 'inference_error'
                    append_jsonl(out / 'errors.jsonl', {
                        'step': step, 'error': repr(exc), 'traceback': traceback.format_exc(),
                    })
                    for attempt in listener.last_attempts:
                        append_jsonl(out / 'raw_generations.jsonl', {'step': step, **attempt})
                    if listener.last_usage:
                        row.update(listener.last_usage)
                    if listener.last_reasoning is not None:
                        append_jsonl(out / 'reasoning_generations.jsonl',
                                     {'step': step, **listener.last_reasoning})
                    writer.writerow({key: row.get(key, '') for key in monitor_fields})
                    monitor_file.flush()
                    print(f'Step {step}: {exc}', flush=True)
                    raise
                hypotheses = result
                record = {'step': step, **result.model_dump(), 'usage': usage,
                          'confidence_validation': listener.last_confidence_validation}
                append_jsonl(out / 'hypotheses_history.jsonl', record)
                # Audit model output separately from the cumulative register:
                # no silent confidence correction, even on empty-rule answers.
                append_jsonl(out / 'model_updates.jsonl', {
                    'step': step,
                    'reported_update': listener.last_attempts[-1].get('parsed_update'),
                    'confidence_validation': listener.last_confidence_validation,
                })
                if listener.last_confidence_validation['status'] != 'ok':
                    append_jsonl(out / 'confidence_anomalies.jsonl', {
                        'step': step,
                        'validation': listener.last_confidence_validation,
                        'raw_model_response': raw,
                    })
                    print(f'Step {step} confidence warning: '
                          f"{listener.last_confidence_validation['message']}", flush=True)
                write_json(out / 'hypotheses_current.json', result.model_dump())
                for attempt in listener.last_attempts:
                    append_jsonl(out / 'raw_generations.jsonl', {'step': step, **attempt})
                if listener.last_reasoning is not None:
                    append_jsonl(out / 'reasoning_generations.jsonl',
                                 {'step': step, **listener.last_reasoning})
                row.update(usage)
                row['rule_count'] = len(result.rules)
                row['status'] = result.decision
            writer.writerow({key: row.get(key, '') for key in monitor_fields})
            monitor_file.flush()
            previous_snapshot = snapshot
            token_status = (
                f", input_tokens={row['input_tokens']}, "
                f"verbose_baseline={row['verbose_baseline_tokens']}, "
                f"saved={row['saved_input_tokens']}, "
                f"output_tokens={row['output_tokens']}"
                if row['input_tokens'] != '' else ''
            )
            print(f"Step {step}/{args.steps}: {args.agents} agents, "
                  f"mean_neighbors={metrics['mean_neighbors']}, "
                  f"rules={row['rule_count']}, status={row['status']}"
                  f"{token_status}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description='I Spy with My LLM Eye: Boids / Qwen pilot')
    parser.add_argument('--model', default='Qwen/Qwen3.5-0.8B')
    parser.add_argument('--agents', type=int, default=10)
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--width', type=float, default=40.0)
    parser.add_argument('--height', type=float, default=40.0)
    parser.add_argument('--speed', type=float, default=2.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-model-len', type=int, default=4096)
    parser.add_argument('--max-output-tokens', type=int, default=512)
    parser.add_argument('--prompt-format', choices=('compact', 'verbose'), default='compact',
                        help='Lossless compact agent tables (default) or original verbose JSON')
    parser.add_argument('--thinking', action='store_true',
                        help='Run a separate bounded Qwen thinking pass before final JSON')
    parser.add_argument('--reasoning-tokens', type=int, default=256)
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.78)
    parser.add_argument('--output-dir', default='runs/boids_qwen_pilot_v5')
    parser.add_argument('--simulate-only', action='store_true')
    args = parser.parse_args()
    if args.steps < 0:
        parser.error('--steps must be >= 0')
    if args.agents < 1:
        parser.error('--agents must be >= 1')
    folder = run(args)
    print('Saved to:', folder.resolve())


if __name__ == '__main__':
    main()
