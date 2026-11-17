"""Reproducible headless runner: save observations separately from metrics."""

import argparse
import json
from pathlib import Path

from adapter import SimulationAdapter


def main():
    parser = argparse.ArgumentParser(description='Run Mesa experiment without Solara')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--out', type=Path, default=Path('runs/seed42'))
    parser.add_argument('--observations-every', type=int, default=1)
    args = parser.parse_args()
    if args.steps < 0 or args.observations_every < 1:
        parser.error('--steps must be >= 0 and --observations-every >= 1')
    args.out.mkdir(parents=True, exist_ok=True)
    simulator = SimulationAdapter()
    simulator.reset(args.seed)
    with (args.out / 'observations.jsonl').open('w', encoding='utf-8') as obs, \
         (args.out / 'metrics.jsonl').open('w', encoding='utf-8') as met:
        for i in range(args.steps + 1):
            step = int(simulator.eval('step'))
            if step % args.observations_every == 0:
                obs.write(json.dumps(simulator.state(), ensure_ascii=False) + '\n')
            met.write(json.dumps({'step': step, 'polarization': simulator.eval('polarization')}) + '\n')
            if i == args.steps or not simulator.model.running:
                break
            simulator.next()
    print(f'Run completed at step {int(simulator.eval("step"))}; output: {args.out}')


if __name__ == '__main__':
    main()
