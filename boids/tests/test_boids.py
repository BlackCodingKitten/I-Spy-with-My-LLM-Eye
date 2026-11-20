from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from boids import BoidsModel, BoidsParameters


def test_complete_snapshot_and_colors():
    model = BoidsModel(BoidsParameters(population_size=10, seed=9))
    for expected_step in range(4):
        if expected_step:
            model.step()
        snap = model.snapshot()
        assert snap['step'] == expected_step
        assert snap['agent_count'] == len(snap['agents']) == 10
        assert len({a['id'] for a in snap['agents']}) == 10
        assert all(a['color'] == ('green' if a['neighbor_count'] >= 2 else 'red')
                   for a in snap['agents'])
        assert all(a['neighbor_count'] == len(a['neighbors']) for a in snap['agents'])
        assert all(0 <= a['position'][0] < 40 and 0 <= a['position'][1] < 40
                   for a in snap['agents'])
        assert all('cohere' not in a and 'vision' not in a for a in snap['agents'])
        assert 'cohere' not in json.dumps(snap)
        for a in snap['agents']:
            for n in a['neighbors']:
                assert n['id'] != a['id']
                assert n['distance'] <= 10.0 + 1e-4


def test_seed_reproducibility():
    settings = BoidsParameters(seed=123, population_size=8)
    x, y = BoidsModel(settings), BoidsModel(settings)
    assert x.snapshot() == y.snapshot()
    for _ in range(4):
        x.step()
        y.step()
        assert x.snapshot() == y.snapshot()


def test_toroidal_neighborhood():
    model = BoidsModel(BoidsParameters(population_size=2, width=40, height=40, vision=3))
    a, b = model.boids
    a.position = np.array([0.5, 0.5])
    b.position = np.array([39.5, 0.5])
    model.refresh_observations()
    assert len(a.visible_neighbors) == 1
    assert a.visible_neighbors[0]['distance'] == 1.0


def test_full_snapshot_written_at_every_step(tmp_path):
    from argparse import Namespace
    from pilot import run

    output = tmp_path / 'smoke_run'
    args = Namespace(
        agents=6, width=40.0, height=40.0, speed=2.0, seed=42,
        output_dir=str(output), simulate_only=True, model='Qwen/Qwen3.5-0.8B',
        steps=3, max_model_len=4096, max_output_tokens=640,
        gpu_memory_utilization=0.78,
    )
    run(args)
    snapshots = [json.loads(line) for line in (output / 'snapshots.jsonl').read_text().splitlines()]
    assert [s['step'] for s in snapshots] == [0, 1, 2, 3]
    assert all(s['agent_count'] == 6 and len(s['agents']) == 6 for s in snapshots)
    assert (output / 'monitor.csv').read_text().count('snapshot_saved') == 4
    assert not (output / 'hypotheses_current.json').exists()
