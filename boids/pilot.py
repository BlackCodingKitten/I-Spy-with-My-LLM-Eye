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


MONITOR_FIELDS = [
    'step', 'agent_count', 'mean_neighbors', 'global_alignment',
    'input_tokens', 'output_tokens', 'latency_seconds', 'finish_reason',
    'attempt', 'verbose_baseline_tokens', 'saved_input_tokens', 'prompt_format',
    'rule_count', 'status', 'generation_quality', 'model_confidence',
    'evidence_transitions', 'evidence_agent_transitions', 'evidence_overhead_tokens',
    'no_evidence_baseline_tokens',
]


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_monitor(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != MONITOR_FIELDS:
            raise ValueError('monitor.csv has a different schema; cannot resume safely')
        return list(reader)


def upsert_monitor(path: Path, row: dict) -> None:
    """Append a step or replace its prior error row without duplicate steps.

    Atomic replace ensures that a resumed run leaves a valid monitor file.
    """
    existing = load_monitor(path)
    step = int(row['step'])
    if step < len(existing):
        if int(existing[step]['step']) != step or existing[step]['status'] != 'inference_error':
            raise ValueError(f'Refusing to replace a completed monitor row {step}')
        existing[step] = {key: row.get(key, '') for key in MONITOR_FIELDS}
    elif step == len(existing):
        existing.append({key: row.get(key, '') for key in MONITOR_FIELDS})
    else:
        raise ValueError(f'Cannot append monitor step {step}: missing earlier rows')
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=MONITOR_FIELDS)
        writer.writeheader()
        writer.writerows(existing)
        stream.flush()
    tmp.replace(path)


def check_existing_run(out: Path, args: argparse.Namespace, parameters: BoidsParameters):
    """Recover only from a prefix of complete steps plus one optional failed step.

    Replay and compare EVERY saved snapshot before any file is touched.
    The private parameters are read solely for configuration validation; they
    NEVER enter the LLM observation or evidence ledger.
    """
    if not out.is_dir():
        raise FileNotFoundError(f'No existing run directory: {out}')
    meta_file = out / 'run_metadata.json'
    if not meta_file.exists():
        raise ValueError('Missing run_metadata.json; refusing unsafe resume')
    meta = json.loads(meta_file.read_text(encoding='utf-8'))
    if meta.get('hypothesis_schema') != 'v5_2_one_rule_max_600_characters':
        raise ValueError('Resume requires a v5.2 run with the same hypothesis schema')
    expected = {
        'planned_steps': args.steps,
        'population_size': args.agents,
        'seed': args.seed,
        'llm_model': None if args.simulate_only else args.model,
        'mode': 'simulation_only' if args.simulate_only else 'vllm_offline',
        'prompt_format': args.prompt_format,
        'max_model_len': args.max_model_len,
        'thinking': bool(getattr(args, 'thinking', False)),
        'reasoning_tokens': getattr(args, 'reasoning_tokens', 256),
    }
    for key, expected_value in expected.items():
        if meta.get(key) != expected_value:
            raise ValueError(f'Resume mismatch for {key}: saved={meta.get(key)!r}, new={expected_value!r}')
    private_file = out / 'ground_truth_PRIVATE.json'
    if not private_file.exists():
        raise ValueError('Missing private configuration file; cannot validate reproducibility')
    private = json.loads(private_file.read_text(encoding='utf-8'))
    for key, value in {'width': args.width, 'height': args.height,
                       'speed': args.speed, 'population_size': args.agents,
                       'seed': args.seed}.items():
        if key in private and private[key] != value:
            raise ValueError(f'Resume simulation parameter mismatch: {key}')

    rows = load_monitor(out / 'monitor.csv')
    if not rows:
        raise ValueError('No monitor steps found; cannot establish a safe resume point')
    for i, row in enumerate(rows):
        if int(row['step']) != i:
            raise ValueError(f'monitor.csv steps are not contiguous at index {i}')
        if row['status'] == 'inference_error' and i != len(rows) - 1:
            raise ValueError('Failed step is not last; refusing ambiguous resume')
    first = len(rows) - 1 if rows[-1]['status'] == 'inference_error' else len(rows)
    if first > args.steps:
        return first, [], None, None, EvidenceLedger(), None
    if any(row['status'] not in ('continue', 'snapshot_saved', 'inference_error') for row in rows):
        raise ValueError('Unexpected run status; refusing resume')
    if args.simulate_only != (rows[0]['status'] == 'snapshot_saved'):
        raise ValueError('Run mode mismatch')

    archived = load_jsonl(out / 'snapshots.jsonl')
    if len(archived) not in (first, first + 1):
        raise ValueError(f'Unexpected snapshot count: {len(archived)} for resume at {first}')
    for i, snapshot in enumerate(archived):
        if snapshot.get('step') != i or len(snapshot['agents']) != args.agents:
            raise ValueError(f'Invalid archived snapshot at step {i}')
    saved_evidence = load_jsonl(out / 'evidence_history.jsonl')
    if len(saved_evidence) != len(archived):
        raise ValueError('Evidence and snapshots have different lengths')
    for i, entry in enumerate(saved_evidence):
        if entry.get('step') != i:
            raise ValueError(f'Evidence archive has a gap at {i}')

    # Validate the complete archived simulation trajectory, including the
    # already-written snapshot for the step that previously failed.
    checking_model = BoidsModel(parameters)
    for i, archived_snapshot in enumerate(archived):
        if i:
            checking_model.step()
        if checking_model.snapshot() != archived_snapshot:
            raise ValueError(f'Simulation replay does not match archived step {i}; no files changed')

    ledger = EvidenceLedger()
    previous_snapshot = None
    for snapshot in archived[:first]:
        ledger.update(snapshot, previous_snapshot)
        previous_snapshot = snapshot
    if not args.simulate_only:
        from listener import Hypotheses
        history = load_jsonl(out / 'hypotheses_history.jsonl')
        if [entry['step'] for entry in history] != list(range(first)):
            raise ValueError('Hypothesis history is incomplete for already successful steps')
        hypotheses = (Hypotheses.model_validate({key: history[-1][key]
                       for key in ('decision', 'rules', 'reason_if_empty') if key in history[-1]})
                      if history else None)
    else:
        hypotheses = None
    return first, archived, previous_snapshot, hypotheses, ledger, meta


def run(args: argparse.Namespace) -> Path:
    parameters = BoidsParameters(
        population_size=args.agents, width=args.width, height=args.height,
        speed=args.speed, seed=args.seed,
    )
    out = Path(args.output_dir)
    resuming = getattr(args, 'resume', False)
    if resuming:
        first, archived, previous_snapshot, hypotheses, evidence_ledger, old_meta = (
            check_existing_run(out, args, parameters))
        if first > args.steps:
            print('Run already complete; no generation performed.', flush=True)
            return out
        # Recreate the EXACT internal simulator state through the last
        # successfully inferred step; never infer state from rounded snapshots.
        model = BoidsModel(parameters)
        for _ in range(first - 1):
            model.step()
        append_jsonl(out / 'resume_events.jsonl', {
            'resumed_utc': datetime.now(timezone.utc).isoformat(),
            'resuming_at_step': first,
            'new_max_output_tokens': args.max_output_tokens,
            'new_max_retry_output_tokens': getattr(args, 'max_retry_output_tokens', 1024),
            'previous_max_output_tokens': old_meta.get('max_output_tokens'),
            'saved_successful_steps_preserved': first,
        })
    else:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f'{out} is not empty: choose a new output directory or use --resume')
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
            'max_retry_output_tokens': getattr(args, 'max_retry_output_tokens', 1024),
            'prompt_format': args.prompt_format,
            'evidence_memory': 'cumulative_observation_only_v5_2',
            'hypothesis_schema': 'v5_2_one_rule_max_600_characters',
            'seed': args.seed,
            'population_size': args.agents,
        })
        first, archived = 0, []
        previous_snapshot = None
        hypotheses = None
        evidence_ledger = EvidenceLedger()
    listener = None
    if not args.simulate_only:
        from listener import SilentListener
        listener = SilentListener(
            model_name=args.model, max_model_len=args.max_model_len,
            max_output_tokens=args.max_output_tokens,
            max_retry_output_tokens=getattr(args, 'max_retry_output_tokens', 1024),
            gpu_memory_utilization=args.gpu_memory_utilization, seed=args.seed,
            thinking=getattr(args, 'thinking', False),
            reasoning_tokens=getattr(args, 'reasoning_tokens', 256),
            prompt_format=args.prompt_format,
        )

    for step in range(first, args.steps + 1):
        if step:
            model.step()
        snapshot = model.snapshot()
        if len(snapshot['agents']) != args.agents:
            raise AssertionError('Snapshot does not contain every agent')
        # The failed step already wrote its snapshot and evidence to disk;
        # reuse those exact records instead of duplicating them.
        already_archived = step < len(archived)
        if already_archived:
            if archived[step] != snapshot:
                raise ValueError(f'Replayed step {step} differs from archive')
        else:
            append_jsonl(out / 'snapshots.jsonl', snapshot)
        evidence_ledger.update(snapshot, previous_snapshot)
        evidence_full = evidence_ledger.to_disk_dict()
        evidence_summary = evidence_ledger.to_prompt_dict()
        if already_archived:
            old_evidence = load_jsonl(out / 'evidence_history.jsonl')[step]
            if {k: v for k, v in old_evidence.items() if k != 'step'} != evidence_full:
                raise ValueError(f'Recovered evidence does not match archive at {step}')
        else:
            append_jsonl(out / 'evidence_history.jsonl', {'step': step, **evidence_full})
        write_json(out / 'evidence_current.json', evidence_full)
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
                upsert_monitor(out / 'monitor.csv', row)
                print(f'Step {step}: {exc}', flush=True)
                raise
            hypotheses = result
            record = {'step': step, **result.model_dump(exclude_none=True), 'usage': usage,
                      'generation_validation': listener.last_generation_validation}
            append_jsonl(out / 'hypotheses_history.jsonl', record)
            append_jsonl(out / 'model_updates.jsonl', {
                'step': step,
                'reported_update': listener.last_attempts[-1].get('parsed_update'),
                'generation_validation': listener.last_generation_validation,
            })
            write_json(out / 'hypotheses_current.json', result.model_dump(exclude_none=True))
            for attempt in listener.last_attempts:
                append_jsonl(out / 'raw_generations.jsonl', {'step': step, **attempt})
            if listener.last_reasoning is not None:
                append_jsonl(out / 'reasoning_generations.jsonl',
                             {'step': step, **listener.last_reasoning})
            row.update(usage)
            row['rule_count'] = len(result.rules)
            row['status'] = result.decision
        upsert_monitor(out / 'monitor.csv', row)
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
    parser.add_argument('--max-model-len', type=int, default=8192)
    parser.add_argument('--max-output-tokens', type=int, default=512)
    parser.add_argument('--prompt-format', choices=('compact', 'verbose'), default='compact',
                        help='Lossless compact agent tables (default) or original verbose JSON')
    parser.add_argument('--thinking', action='store_true',
                        help='Run a separate bounded Qwen thinking pass before final JSON')
    parser.add_argument('--reasoning-tokens', type=int, default=256)
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.78)
    parser.add_argument('--output-dir', default='runs/boids_qwen_pilot_v5_2')
    parser.add_argument('--resume', action='store_true',
                        help='Verify and resume an interrupted run in its existing directory')
    parser.add_argument('--max-retry-output-tokens', type=int, default=1024,
                        help='Second-attempt budget ONLY if first JSON hits output limit')
    parser.add_argument('--simulate-only', action='store_true')
    args = parser.parse_args()
    if args.steps < 0:
        parser.error('--steps must be >= 0')
    if args.agents < 1:
        parser.error('--agents must be >= 1')
    if args.max_output_tokens < 1 or args.max_retry_output_tokens < args.max_output_tokens:
        parser.error('Output budgets must be positive and retry budget >= first budget')
    folder = run(args)
    print('Saved to:', folder.resolve())


if __name__ == '__main__':
    main()
