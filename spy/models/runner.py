"""Shared, reproducible MapReduce pipeline; checkpoint-specific entrypoints are thin."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
from uuid import uuid4

from spy.contracts import validate_agent_contract
from spy.manifest import describe_simulation
from spy.prompt import (ROOT, RULE_JSON_SCHEMA, get_simulations,
    partition_simulations_into_batches, partition_rule_sets_into_groups,
    parse_and_normalize_rules, build_reconstruction_messages, strip_code_fences,
    ensure_agent_skeleton)

MAX_MODEL_LEN = 65536
MAX_TOKENS = 16384
MAX_BATCH_TOKENS = 28000
MAX_THINKING_TOKENS = 3072
TEMPERATURE = 0.6
SEED = 42


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def generate_and_save(model, messages, directory, **kwargs):
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / 'messages.json', messages)
    model.last_usage = model.last_raw_output = None
    write_json(directory / 'generation_options.json', kwargs)
    try:
        response = model.generate(messages, **kwargs)
    except Exception as exc:
        write_json(directory / 'error.json', {'type': type(exc).__name__, 'message': str(exc)})
        raise
    finally:
        if model.last_raw_output is not None:
            (directory / 'raw_output.txt').write_text(model.last_raw_output, encoding='utf-8')
        if model.last_usage is not None:
            write_json(directory / 'usage.json', model.last_usage)
    (directory / 'response.txt').write_text(response, encoding='utf-8')
    return response


def infer_json_with_retry(model, messages, artifact_dir, thinking_tokens=MAX_THINKING_TOKENS):
    attempts = [(True, thinking_tokens, None), (True, max(1, thinking_tokens // 2), None), (False, 0, RULE_JSON_SCHEMA)]
    records = []
    last_error = None
    for idx, (thinking, budget, schema) in enumerate(attempts, 1):
        directory = artifact_dir / f'attempt_{idx:02d}'
        record = {'attempt': idx, 'success': False}
        try:
            response = generate_and_save(model, messages, directory, enable_thinking=thinking,
                max_thinking_tokens=budget, json_schema=schema)
            rules = parse_and_normalize_rules(response)
            record['success'] = True
        except (RuntimeError, ValueError) as exc:
            last_error = exc
            record['error'] = str(exc)
            write_json(directory / 'failure.json', record)
        finally:
            record['usage'] = model.last_usage
            records.append(record)
            write_json(artifact_dir / 'attempts.json', records)
        if record['success']:
            return rules, records
    raise RuntimeError('All JSON inference attempts failed') from last_error


def sum_usage(records):
    usages = [r['usage'] for r in records if r.get('usage') is not None]
    return {'attempts': len(records), 'attempts_with_usage': len(usages),
            'total_prompt_tokens': sum(u['prompt_tokens'] for u in usages),
            'total_completion_tokens': sum(u['completion_tokens'] for u in usages)}


def run(system, skeleton_path, interfaces_path=None, limit=None, max_batch_tokens=MAX_BATCH_TOKENS,
        max_sims_per_batch=None, *, model_id, seed=SEED, temperature=TEMPERATURE,
        max_model_len=MAX_MODEL_LEN, max_tokens=MAX_TOKENS, max_thinking_tokens=MAX_THINKING_TOKENS,
        gpu_memory_utilization=0.85, holdout=0, data_dir=None):
    skeleton_path = ensure_agent_skeleton(system, skeleton_path)
    if limit is not None and limit <= 0 or holdout < 0:
        raise ValueError('limit must be positive and holdout nonnegative')
    all_sims = get_simulations(system, data_dir)
    if holdout >= len(all_sims):
        raise ValueError('Holdout leaves no inference data')
    reserved = all_sims[-holdout:] if holdout else []
    available = all_sims[:-holdout] if holdout else all_sims
    candidates = available[:limit] if limit is not None else available
    if not candidates:
        raise ValueError('No candidate simulations')
    skeleton = skeleton_path.read_text(encoding='utf-8')
    interfaces = interfaces_path.read_text(encoding='utf-8') if interfaces_path else ''
    output = ROOT / 'output' / model_id.split('/')[-1].lower() / system / (datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    manifest = [dict(describe_simulation(p), label=f'SIM_{i:04d}') for i, p in enumerate(candidates, 1)]
    meta = {'protocol': 'hierarchical_map_reduce_v2', 'status': 'started', 'model_id': model_id,
        'system': system, 'data_dir': str(Path(data_dir).resolve()) if data_dir else None, 'candidate_simulations': [p.name for p in candidates],
        'included_simulations': [], 'observation_manifest': manifest,
        'reserved_test_simulations': [describe_simulation(p) for p in reserved],
        'max_batch_tokens': max_batch_tokens, 'max_sims_per_batch': max_sims_per_batch,
        'seed': seed, 'temperature': temperature, 'max_model_len': max_model_len,
        'max_tokens': max_tokens, 'max_thinking_tokens': max_thinking_tokens,
        'gpu_memory_utilization': gpu_memory_utilization, 'dtype': 'bfloat16',
        'top_p': 0.95, 'repetition_penalty': 1.05, 'observation_float_decimals': None,
        'skeleton_sha256': hashlib.sha256(skeleton.encode()).hexdigest(),
        'prompt_sha256': hashlib.sha256((ROOT / 'spy/prompt.py').read_bytes()).hexdigest()}
    packages = {}
    for package in ('vllm','torch','transformers','mesa','numpy'):
        try: packages[package] = version(package)
        except PackageNotFoundError: packages[package] = None
    meta['package_versions'] = packages
    write_json(output / 'run.json', meta)
    (output / "agent_skeleton_used.py").write_text(skeleton, encoding="utf-8")
    if interfaces:
        (output / "interfaces_used.txt").write_text(interfaces, encoding="utf-8")
    try:
        from spy.vllm import VllmModel
        model = VllmModel(model_id=model_id, enable_thinking=True, tensor_parallel_size=1,
            gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len,
            max_tokens=max_tokens, max_thinking_tokens=max_thinking_tokens, temperature=temperature, seed=seed)
        current = []
        seen = set()
        for idx, paths, messages, tokens in partition_simulations_into_batches(model, candidates,
                max_batch_tokens=max_batch_tokens, max_sims_per_batch=max_sims_per_batch):
            label = f'BATCH_{idx:04d}'
            print(f'[MAP {idx}] {len(paths)} trajectories | {tokens} tokens', flush=True)
            directory = output / 'map_batches' / f'batch_{idx:04d}'
            rules, records = infer_json_with_retry(model, messages, directory, max_thinking_tokens)
            seen.update(p.name for p in paths)
            write_json(directory / 'result.json', {'batch_index': idx, 'simulations': [p.name for p in paths], 'input_tokens': tokens, 'extracted': rules, 'attempts': len(records)})
            current.append((label, rules))
        if seen != {p.name for p in candidates}:
            raise RuntimeError('Incomplete observation coverage')
        meta['included_simulations'] = [p.name for p in candidates]
        meta['num_map_batches'] = len(current)
        meta['status'] = 'mapped'
        write_json(output / 'run.json', meta)
        level = 0
        while len(current) > 1:
            level += 1
            groups = list(partition_rule_sets_into_groups(model, current, level=level, max_reduce_tokens=max_batch_tokens))
            if len(groups) >= len(current):
                raise RuntimeError('Reduce cannot merge any pair within the context budget; increase context or reduce specification size explicitly')
            nxt = []
            for idx, items, messages, tokens in groups:
                if len(items) == 1:  # no unnecessary lossy LLM rewrite
                    nxt.append(items[0]); continue
                directory = output / 'reduce_levels' / f'level_{level:02d}_group_{idx:04d}'
                print(f'[REDUCE {level}/{idx}] {len(items)} rule sets | {tokens} tokens', flush=True)
                rules, records = infer_json_with_retry(model, messages, directory, max_thinking_tokens)
                write_json(directory / 'result.json', {'level': level, 'sources': [x[0] for x in items], 'consolidated': rules})
                nxt.append((f'REDUCE_L{level}_{idx:04d}', rules))
            current = nxt
        rules = current[0][1]
        write_json(output / 'final_rules.json', rules)
        meta.update(status='rules_complete', num_reduce_levels=level)
        write_json(output / 'run.json', meta)
        code = strip_code_fences(generate_and_save(model, build_reconstruction_messages(rules, skeleton, interfaces), output / 'reconstruction'))
        code_path = output / 'agents_inferred.py'
        code_path.write_text(code, encoding='utf-8')
        report = validate_agent_contract(code, system, skeleton=skeleton)
        write_json(output / 'reconstruction' / 'contract_check.json', report)
        meta['status'] = 'complete' if report['contract_compliant'] and report['static_security_passed'] else 'contract_failed'
        return code_path
    except Exception as exc:
        meta['status'] = 'failed'
        meta['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        # Include all completed/failed attempts, even if a batch exhausted its retries.
        all_attempts = []
        for path in output.rglob('attempts.json'):
            all_attempts.extend(json.loads(path.read_text(encoding='utf-8')))
        write_json(output / 'inference' / 'usage.json', sum_usage(all_attempts))
        write_json(output / 'run.json', meta)


def main(checkpoints, default):
    p = argparse.ArgumentParser(description='Blind hierarchical MapReduce ABM reconstruction')
    p.add_argument('system', choices=('schelling', 'boids'))
    p.add_argument('--model', choices=checkpoints, default=default)
    p.add_argument('--skeleton', type=Path)
    p.add_argument('--interfaces', type=Path)
    p.add_argument('--limit', type=int)
    p.add_argument('--data-dir', type=Path, help='Explicit native dataset directory')
    p.add_argument('--holdout', type=int, default=0, help='Reserve last N sorted simulations; default uses all')
    p.add_argument('--batch-tokens', type=int, default=MAX_BATCH_TOKENS)
    p.add_argument('--max-batch-sims', type=int)
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--temperature', type=float, default=TEMPERATURE)
    p.add_argument('--context', type=int, default=MAX_MODEL_LEN)
    p.add_argument('--max-tokens', type=int, default=MAX_TOKENS)
    p.add_argument('--thinking-tokens', type=int, default=MAX_THINKING_TOKENS)
    p.add_argument('--gpu-memory-utilization', type=float, default=.85)
    a = p.parse_args()
    path = run(a.system, a.skeleton or ROOT / a.system / 'agent_skeleton.py', a.interfaces, a.limit,
        a.batch_tokens, a.max_batch_sims, model_id=checkpoints[a.model], seed=a.seed,
        temperature=a.temperature, max_model_len=a.context, max_tokens=a.max_tokens,
        max_thinking_tokens=a.thinking_tokens, gpu_memory_utilization=a.gpu_memory_utilization, holdout=a.holdout, data_dir=a.data_dir)
    print(path, flush=True)
