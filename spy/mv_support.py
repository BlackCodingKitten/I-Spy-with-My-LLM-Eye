"""Researcher-side MultiVeStA configuration. Never include these values in prompts."""
import json
import os
from pathlib import Path
from spy.contracts import ROOT, load_inferred_agent_class


def configuration(system):
    agent_path = os.environ.get('LLM_SPY_AGENT_FILE')
    output = Path(os.environ.get(f'{system.upper()}_LOG_DIR', str(ROOT/'output'/'multivesta'/system/'native'))).resolve()
    protected = ROOT/system/f'{system}_logs'
    if agent_path and (output == protected or output.is_relative_to(protected)):
        raise ValueError('Reconstructed logs must not enter the original inference dataset')
    output.mkdir(parents=True, exist_ok=True)
    overrides = json.loads(os.environ.get('LLM_SPY_SCENARIO_JSON', '{}'))
    allowed = {'width', 'height', 'density', 'minority_pc'} if system == 'schelling' else {'width', 'height', 'population_size'}
    if not isinstance(overrides, dict) or set(overrides) - allowed:
        raise ValueError('Only environmental scenario overrides are allowed')
    cls = (load_inferred_agent_class(Path(agent_path), system, execute_reviewed=os.environ.get('LLM_SPY_REVIEWED')=='1') if agent_path else None)
    return cls, output, overrides


def optional_number(agent, name, cast=float):
    value = getattr(agent, name, None) if agent is not None else None
    if value is None:
        return None
    try:
        return cast(value)
    except (ValueError, TypeError, OverflowError):
        return None
