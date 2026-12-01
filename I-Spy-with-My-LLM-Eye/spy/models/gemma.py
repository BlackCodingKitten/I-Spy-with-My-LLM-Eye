import argparse
from datetime import datetime
import json
import random
from pathlib import Path

from spy.prompt import (
    ROOT,
    RULE_JSON_SCHEMA,
    get_simulations,
    pack_simulations_within_budget,
    save_rules,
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
MAX_TOKENS = 20480
MAX_OBS_TOKENS = 44000
MAX_THINKING_TOKENS = 8192
TEMPERATURE = 0.6
SEED = random.randint(0, 2**32 - 1)


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def generate_and_save(
    model,
    messages,
    directory: Path,
    *,
    json_schema: dict | None = None,
    max_thinking_tokens: int | None = None,
    enable_thinking: bool | None = None,
) -> str:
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
        if model.last_raw_output is not None:
            (directory / "raw_output.txt").write_text(model.last_raw_output, encoding="utf-8")
        if model.last_usage is not None:
            write_json(directory / "usage.json", model.last_usage)
    (directory / "response.txt").write_text(response, encoding="utf-8")
    return response


def infer_and_save(model, messages, infer_dir: Path, num_simulations: int) -> dict:
    attempts = [
        {"enable_thinking": True, "max_thinking_tokens": MAX_THINKING_TOKENS, "json_schema": None},
        {"enable_thinking": True, "max_thinking_tokens": 4096, "json_schema": None},
        {"enable_thinking": False, "max_thinking_tokens": 0, "json_schema": RULE_JSON_SCHEMA},
    ]
    last_error = None
    for idx, cfg in enumerate(attempts, 1):
        try:
            response = generate_and_save(
                model,
                messages,
                infer_dir,
                json_schema=cfg["json_schema"],
                enable_thinking=cfg["enable_thinking"],
                max_thinking_tokens=cfg["max_thinking_tokens"],
            )
            return save_rules(response, infer_dir, num_simulations)
        except (RuntimeError, ValueError, json.JSONDecodeError) as exc:
            last_error = exc
            print(
                f"  [Warning] Attempt {idx}/{len(attempts)} failed: {exc}",
                flush=True,
            )
    raise RuntimeError("All inference attempts failed") from last_error


def run(
    system: str,
    skeleton_path: Path,
    interfaces_path: Path | None = None,
    limit: int | None = 8,
):
    if interfaces_path is not None and not interfaces_path.is_file():
        raise FileNotFoundError(f"Missing interfaces file: {interfaces_path}")

    all_simulations = get_simulations(system)
    candidate_sims = all_simulations if limit is None else all_simulations[:limit]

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

    included_sims, messages, input_tokens = pack_simulations_within_budget(
        model,
        candidate_sims,
        max_input_tokens=MAX_OBS_TOKENS,
    )

    write_json(output / "run.json", {
        "protocol": "observe_then_synthesize_v1",
        "model_id": MODEL_ID,
        "system": system,
        "candidate_simulations": [p.name for p in candidate_sims],
        "included_simulations": [p.name for p in included_sims],
        "excluded_simulations": [p.name for p in candidate_sims if p not in included_sims],
        "input_tokens": input_tokens,
        "enable_thinking": True,
        "seed": SEED,
        "temperature": TEMPERATURE,
        "max_model_len": MAX_MODEL_LEN,
        "max_tokens": MAX_TOKENS,
        "max_obs_tokens": MAX_OBS_TOKENS,
        "max_thinking_tokens": MAX_THINKING_TOKENS,
    })

    print(
        f"Observe-Then-Synthesize: {len(included_sims)}/{len(candidate_sims)} simulations "
        f"| {input_tokens} input tokens",
        flush=True,
    )

    rules = infer_and_save(model, messages, output / "inference", len(included_sims))
    write_json(output / "final_rules.json", rules)

    if not skeleton_path.is_file():
        ensure_agent_skeleton(system, skeleton_path)
        print(f"Generated neutral agent skeleton: {skeleton_path}", flush=True)

    skeleton = skeleton_path.read_text(encoding="utf-8")
    interfaces = interfaces_path.read_text(encoding="utf-8") if interfaces_path else ""
    recon_messages = build_reconstruction_messages(rules, skeleton, interfaces)
    raw_code = generate_and_save(model, recon_messages, output / "reconstruction")
    code = strip_code_fences(raw_code)
    code_path = output / "agents_inferred.py"
    code_path.write_text(code, encoding="utf-8")
    try:
        compile(code, str(code_path), "exec")
        print(f"Generated code: {code_path}", flush=True)
    except SyntaxError as exc:
        (output / "reconstruction" / "syntax_error.txt").write_text(str(exc), encoding="utf-8")
        print(f"Generated code with syntax errors (saved for inspection): {code_path}", flush=True)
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
        default=8,
        help="Max candidate simulations to pack into context (default: 8)",
    )
    args = parser.parse_args()
    skeleton = args.skeleton or ROOT / args.system / "agent_skeleton.py"
    run(args.system, skeleton, args.interfaces, limit=args.limit)


if __name__ == "__main__":
    main()