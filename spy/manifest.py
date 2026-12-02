"""Private researcher-side dataset provenance. Never include these records in LLM prompts."""
import hashlib
import json
from pathlib import Path


def describe_simulation(path: Path) -> dict:
    digest = hashlib.sha256()
    first = None
    n = 0
    with path.open('rb') as stream:
        for line in stream:
            digest.update(line)
            if line.strip():
                if first is None:
                    first = json.loads(line)
                n += 1
    if first is None or 'seed' not in first:
        raise ValueError(f'Missing simulation seed: {path}')
    if first.get('implementation') == 'inferred':
        raise ValueError(f'Reconstructed logs are not valid reference data: {path}')
    return {'name': path.name, 'sha256': digest.hexdigest(), 'seed': int(first['seed']), 'states': n}


def overlap(a: dict, b: dict) -> bool:
    return any(a.get(k) is not None and a.get(k) == b.get(k) for k in ('name', 'sha256', 'seed'))
