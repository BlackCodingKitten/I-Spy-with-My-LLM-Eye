"""Provider-independent inputs and outputs for incremental ABM rule inference."""
import json
from pathlib import Path
from collections.abc import Iterator

ROOT = Path(__file__).resolve().parent
SIMULATION_DIRS = {
    'boids': ROOT / 'boids' / 'boids_logs',
    'schelling': ROOT / 'schelling' / 'schelling_logs',
}

SYSTEM_PROMPT = """You are observing an unknown multi-agent system.
Your task is to discover and reconstruct the underlying set of rules that govern the behavior of the agents within the observed system.
Infer these rules exclusively from the provided observations. Do not merely describe the observed behavior: identify the mechanisms that generate it.
You will receive complete independent simulation trajectories, one simulation at a time, together with the previously inferred rules. Each trajectory contains all recorded states in chronological order.
After each simulation, reevaluate the previous rules, preserve those supported by evidence, revise or reject contradicted rules, and introduce new rules when justified. Return the entire updated specification, not just its changes.
For each rule, identify its conditions, inputs, operations, consequences, and any parameters that can be inferred. Express it in natural language and mathematical or algorithmic form. Reference supporting and contradicting observations using simulation numbers, steps and agent identifiers where applicable. Distinguish observations from hypotheses and identify aspects that remain undetermined. Do not count previously reported evidence as newly observed evidence.
Do not assume the system corresponds to a known model. Do not invent missing evidence or parameters.
Your ultimate objective is a rule specification sufficiently precise to support an independent executable implementation of the agent behavior.
Return only a valid JSON object conforming to the supplied response format, without Markdown fences."""

RULE_FORMAT = {
    'rules': [{
        'rule_id': 'R001',
        'description': '',
        'formalization': '',
        'supporting_evidence': [],
        'contradicting_evidence': [],
        'status': 'candidate',
    }],
    'undetermined_aspects': [],
    'rejected_rules': [],
}

RECONSTRUCTION_PROMPT = """Implement the inferred behavioral rules in the supplied Python agent skeleton.
Preserve the class and method signatures. Implement only the missing behavioral logic using the supplied interfaces and permitted libraries. Do not modify the simulation infrastructure. Do not assume a known model or introduce unsupported mechanisms as established rules. Where an implementation choice is unavoidable because the specification is incomplete, document the assumption in a code comment.
Return only the complete Python source code, without Markdown fences."""

AGENT_FIELDS = ('id', 'position', 'type', 'direction')


def get_simulations(system: str) -> list[Path]:
    directory = SIMULATION_DIRS[system]
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    files = sorted(p for p in directory.glob('simulation_*.jsonl') if p.is_file())
    if not files:
        raise FileNotFoundError(f'No simulation JSONL files in {directory}')
    return files


def load_simulation(path: Path) -> dict:
    """Keep every recorded state and agent, excluding hidden rule parameters."""
    states = []
    dimensions = None
    torus = None
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            step = record['step']
            if step != len(states):
                raise ValueError(f'{path}: expected step {len(states)}, got {step}')
            current_dimensions = record.get('space_dimensions', record.get('parameters', {}).get('grid_dimensions'))
            if not states:
                dimensions = current_dimensions
                torus = record.get('torus')
            elif current_dimensions != dimensions or record.get('torus') != torus:
                raise ValueError(f'{path}: changing space metadata')
            agents = []
            for agent in record['agents']:
                # Require identity and position; retain other observable fields if present.
                observed = {'id': agent['id'], 'position': agent['position']}
                observed.update({k: agent[k] for k in AGENT_FIELDS[2:] if k in agent})
                agents.append(observed)
            states.append({'step': step, 'agents': agents})
    if not states:
        raise ValueError(f'{path}: empty simulation')
    result = {'states': states}
    if dimensions is not None:
        result['space_dimensions'] = dimensions
    if torus is not None:
        result['torus'] = torus
    return result


def compact_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def empty_rules() -> dict:
    return {'rules': [], 'undetermined_aspects': [], 'rejected_rules': []}


def build_messages(path: Path, previous_rules: dict, simulation_number: int) -> list[dict[str, str]]:
    payload = {
        'simulation_number': simulation_number,
        'previous_rules': previous_rules,
        'simulation': load_simulation(path),
    }
    return [
        {'role': 'system', 'content': SYSTEM_PROMPT + '\n\nResponse format example:\n' + compact_json(RULE_FORMAT) + '\nAllowed active rule statuses: candidate, supported, revised. Retain stable rule IDs; put rejected rules in rejected_rules with their IDs and reasons.'},
        {'role': 'user', 'content': 'Analyze the complete simulation and update the inferred rules.\n' + compact_json(payload)},
    ]


def iter_simulations(system: str) -> Iterator[Path]:
    yield from get_simulations(system)


def save_rules(response: str, output_dir: Path, simulation_number: int) -> dict:
    rules = json.loads(response)
    if not isinstance(rules, dict) or set(rules) != set(empty_rules()) or any(not isinstance(v, list) for v in rules.values()):
        raise ValueError('Invalid rule response structure')
    ids = set()
    for rule in rules['rules']:
        if not isinstance(rule, dict) or set(rule) != set(RULE_FORMAT['rules'][0]):
            raise ValueError('Invalid active rule structure')
        if any(not isinstance(rule[k], str) for k in ('rule_id', 'description', 'formalization', 'status')) or not rule['rule_id'] or rule['rule_id'] in ids:
            raise ValueError('Invalid or duplicate rule ID or text field')
        if rule['status'] not in ('candidate', 'supported', 'revised') or any(not isinstance(rule[k], list) for k in ('supporting_evidence', 'contradicting_evidence')):
            raise ValueError('Invalid rule status or evidence')
        ids.add(rule['rule_id'])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f'rules_{simulation_number:04d}.json').write_text(json.dumps(rules, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    return rules


def build_reconstruction_messages(rules: dict, skeleton: str, interfaces: str = '') -> list[dict[str, str]]:
    return [
        {'role': 'system', 'content': RECONSTRUCTION_PROMPT},
        {'role': 'user', 'content': compact_json({'inferred_rules': rules, 'agent_skeleton': skeleton, 'available_interfaces': interfaces})},
    ]
