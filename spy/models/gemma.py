import argparse
from datetime import datetime
import json
import random
from pathlib import Path

from spy.evaluate import validate_agent_contract
from spy.prompt import (
    ROOT,
    RULE_JSON_SCHEMA,
    get_simulations,
    partition_simulations_into_batches,
    partition_rule_sets_into_groups,
    parse_and_normalize_rules,
    build_reconstruction_messages,
    strip_code_fences,
    ensure_agent_skeleton,
)


MODEL_ID = "google/gemma-4-E4B-it"
OUTPUT_ROOT = ROOT / "output" / "gemma-4-e4b"

# MODEL_ID = "google/gemma-4-12B-it"
# OUTPUT_ROOT = ROOT / "output" / "gemma-4-12b"

# MODEL_ID = "google/gemma-4-31B-it"
# OUTPUT_ROOT = ROOT / "output" / "gemma-4-31b"

MAX_MODEL_LEN = 65536
MAX_TOKENS = 16384
MAX_BATCH_TOKENS = 28000
MAX_THINKING_TOKENS = 3072
TEMPERATURE = 0.6
SEED = random.randint(0, 2**32 - 1)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def generate_and_save(
    model,
    messages,
    directory: Path,
    *,
    json_schema: dict | None = None,
    max_thinking_tokens: int | None = None,
    enable_thinking: bool | None = None,
    save_artifacts: bool = True,
) -> str:
    if save_artifacts:
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "messages.json", messages)
    try:
        response = model.generate(
            messages,
            json_schema=json_schema,
            max_thinking_tokens=max_thinking_tokens,
            enable_thinking=enable_thinking,
        )
    finally:
        if save_artifacts:
            if model.last_raw_output is not None:
                (directory / "raw_output.txt").write_text(model.last_raw_output, encoding="utf-8")
            if model.last_usage is not None:
                write_json(directory / "usage.json", model.last_usage)
    if save_artifacts:
        (directory / "response.txt").write_text(response, encoding="utf-8")
    return response


def infer_json_with_retry(
    model,
    messages,
    artifact_dir: Path,
    *,
    save_artifacts: bool = False,
) -> tuple[dict, dict | None]:
    attempts = [
        {"enable_thinking": True, "max_thinking_tokens": MAX_THINKING_TOKENS, "json_schema": None},
        {"enable_thinking": True, "max_thinking_tokens": 1536, "json_schema": None},
        {"enable_thinking": False, "max_thinking_tokens": 0, "json_schema": RULE_JSON_SCHEMA},
    ]
    last_error = None
    for idx, cfg in enumerate(attempts, 1):
        try:
            response = generate_and_save(
                model,
                messages,
                artifact_dir,
                json_schema=cfg["json_schema"],
                enable_thinking=cfg["enable_thinking"],
                max_thinking_tokens=cfg["max_thinking_tokens"],
                save_artifacts=save_artifacts,
            )
            parsed = parse_and_normalize_rules(response)
            return parsed, dict(model.last_usage) if model.last_usage else None
        except (RuntimeError, ValueError, json.JSONDecodeError) as exc:
            last_error = exc
            print(
                f"  [Warning] Attempt {idx}/{len(attempts)} failed: {exc}",
                flush=True,
            )
    raise RuntimeError("All JSON inference attempts failed") from last_error


def run(
    system: str,
    skeleton_path: Path,
    interfaces_path: Path | None = None,
    limit: int | None = None,
    max_batch_tokens: int = MAX_BATCH_TOKENS,
    max_sims_per_batch: int | None = None,
):
    skeleton_path = ensure_agent_skeleton(system, skeleton_path)
    if interfaces_path is not None and not interfaces_path.is_file():
        raise FileNotFoundError(f"Missing interfaces file: {interfaces_path}")

    all_simulations = get_simulations(system)
    candidate_sims = all_simulations if not limit else all_simulations[:limit]

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = OUTPUT_ROOT / system / run_id
    output.mkdir(parents=True, exist_ok=False)

    from spy.vllm import VllmModel
    model = VllmModel(
        model_id=MODEL_ID,
        enable_thinking=True,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.85,
        max_model_len=MAX_MODEL_LEN,
        max_tokens=MAX_TOKENS,
        max_thinking_tokens=MAX_THINKING_TOKENS,
        temperature=TEMPERATURE,
        seed=SEED,
    )

    batches = list(
        partition_simulations_into_batches(
            model,
            candidate_sims,
            max_batch_tokens=max_batch_tokens,
            max_sims_per_batch=max_sims_per_batch,
        )
    )
    included_sims = [p for _, paths, _, _ in batches for p in paths]

    print(
        f"Hierarchical Map-Reduce: {len(included_sims)}/{len(candidate_sims)} simulations "
        f"split into {len(batches)} independent batches",
        flush=True,
    )

    # --- PHASE 1: MAP (every simulation processed independently) ---
    map_dir = output / "map_batches"
    map_dir.mkdir(parents=True, exist_ok=True)
    current_rule_sets: list[tuple[str, dict]] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0

    for batch_idx, batch_paths, batch_msgs, in_tokens in batches:
        batch_label = f"BATCH_{batch_idx:04d}"
        print(
            f"[MAP {batch_idx}/{len(batches)}] {len(batch_paths)} sims | {in_tokens} input tokens",
            flush=True,
        )
        batch_rules, usage = infer_json_with_retry(
            model,
            batch_msgs,
            map_dir / f"batch_{batch_idx:04d}",
            save_artifacts=False,
        )
        if usage:
            total_prompt_tokens += usage.get("prompt_tokens", 0)
            total_completion_tokens += usage.get("completion_tokens", 0)
        write_json(map_dir / f"batch_{batch_idx:04d}.json", {
            "batch_index": batch_idx,
            "simulations": [p.name for p in batch_paths],
            "input_tokens": in_tokens,
            "usage": usage,
            "extracted": batch_rules,
        })
        current_rule_sets.append((batch_label, batch_rules))

    # --- PHASE 2: TREE REDUCE (bounded consolidation until 1 rule set remains) ---
    reduce_dir = output / "reduce_levels"
    reduce_level = 0
    while len(current_rule_sets) > 1:
        reduce_level += 1
        groups = list(
            partition_rule_sets_into_groups(
                model,
                current_rule_sets,
                level=reduce_level,
                max_reduce_tokens=max_batch_tokens,
            )
        )
        next_rule_sets: list[tuple[str, dict]] = []
        for group_idx, group_items, group_msgs, in_tokens in groups:
            print(
                f"[REDUCE L{reduce_level} | {group_idx}/{len(groups)}] "
                f"merging {len(group_items)} rule sets | {in_tokens} input tokens",
                flush=True,
            )
            merged_rules, usage = infer_json_with_retry(
                model,
                group_msgs,
                reduce_dir / f"level_{reduce_level:02d}_group_{group_idx:04d}",
                save_artifacts=(len(groups) == 1),
            )
            if usage:
                total_prompt_tokens += usage.get("prompt_tokens", 0)
                total_completion_tokens += usage.get("completion_tokens", 0)
            write_json(reduce_dir / f"level_{reduce_level:02d}_group_{group_idx:04d}.json", {
                "level": reduce_level,
                "group_index": group_idx,
                "sources": [lbl for lbl, _ in group_items],
                "input_tokens": in_tokens,
                "usage": usage,
                "consolidated": merged_rules,
            })
            next_rule_sets.append((f"REDUCE_L{reduce_level}_{group_idx:04d}", merged_rules))
        current_rule_sets = next_rule_sets

    rules = current_rule_sets[0][1]
    write_json(output / "final_rules.json", rules)
    write_json(output / "inference" / "usage.json", {
        "total_map_batches": len(batches),
        "total_reduce_levels": reduce_level,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
    })

    write_json(output / "run.json", {
        "protocol": "hierarchical_map_reduce_v1",
        "model_id": MODEL_ID,
        "system": system,
        "candidate_simulations": [p.name for p in candidate_sims],
        "included_simulations": [p.name for p in included_sims],
        "excluded_simulations": [p.name for p in candidate_sims if p not in included_sims],
        "num_map_batches": len(batches),
        "num_reduce_levels": reduce_level,
        "max_batch_tokens": max_batch_tokens,
        "max_sims_per_batch": max_sims_per_batch,
        "enable_thinking": True,
        "seed": SEED,
        "temperature": TEMPERATURE,
        "max_model_len": MAX_MODEL_LEN,
        "max_tokens": MAX_TOKENS,
        "max_thinking_tokens": MAX_THINKING_TOKENS,
    })

    # --- PHASE 3: RECONSTRUCTION & CONTRACT CHECK ---
    skeleton = skeleton_path.read_text(encoding="utf-8")
    interfaces = interfaces_path.read_text(encoding="utf-8") if interfaces_path else ""
    recon_messages = build_reconstruction_messages(rules, skeleton, interfaces)
    raw_code = generate_and_save(model, recon_messages, output / "reconstruction")
    code = strip_code_fences(raw_code)
    code_path = output / "agents_inferred.py"
    code_path.write_text(code, encoding="utf-8")

    contract_report = validate_agent_contract(code, system)
    write_json(output / "reconstruction" / "contract_check.json", contract_report)
    if contract_report["contract_compliant"]:
        print(f"Generated contract-compliant code: {code_path}", flush=True)
    else:
        print(
            f"Generated code with contract issues {contract_report['issues']}: {code_path}",
            flush=True,
        )
    return code_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", choices=("boids", "schelling"))
    parser.add_argument(
        "--skeleton",
        type=Path,
        help="Agent skeleton (default: <system>/agent_skeleton.py)",
    )
    parser.add_argument("--interfaces", type=Path, help="Optional interface documentation")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on total simulations (default: None = ALL simulations)",
    )
    parser.add_argument(
        "--batch-tokens",
        type=int,
        default=MAX_BATCH_TOKENS,
        help=f"Max input tokens per MAP batch (default: {MAX_BATCH_TOKENS})",
    )
    parser.add_argument(
        "--max-batch-sims",
        type=int,
        default=None,
        help="Max simulations per MAP batch (set 1 for strictly one simulation at a time)",
    )
    args = parser.parse_args()
    skeleton = args.skeleton or ROOT / args.system / "agent_skeleton.py"
    run(
        args.system,
        skeleton,
        args.interfaces,
        limit=args.limit,
        max_batch_tokens=args.batch_tokens,
        max_sims_per_batch=args.max_batch_sims,
    )


if __name__ == "__main__":
    main()