# Comfortably Dumb: *How an Ignorant External LLM Learns by Simply Watching Agents*

**Schelling Observation** · Standalone Mesa 3.5.2 environment

> **Research question:** Can an external, locally running LLM recover the hidden decision rules of a simulation by watching its behavior—without access to source code or the ability to intervene?

## About this environment

Residential sorting on a discrete grid; agents relocate according to the composition of their neighborhood.

The simulation, its evaluator metrics and its optional LLM observer are separate components. The observer reads public snapshots after Mesa steps; it does not control the agents or inspect their implementation. Hypotheses are updated through repeated local Ollama inference calls—not by fine-tuning model weights.

| Property | Value |
| --- | --- |
| Mesa environment | **Schelling** |
| Initial GUI configuration | 8 × 8 grid · density 0.5 · minority fraction 0.5 · homophily 0.4 · Moore radius 1 · seed 42 |
| LLM-visible data | IDs, grid coordinates, anonymous A/B group labels and observation steps |
| Main evaluator observable | `ratio_happy` |
| Local model | `qwen3.5:4b-q4_K_M` |
| Supported modes | GUI, headless, block observer, continuous observer |

## Requirements

- **Python 3.12+**, preferably with [`uv`](https://docs.astral.sh/uv/)
- **Mesa 3.5.2**, with visualization dependencies (installed by `uv sync`)
- **Ollama** and locally available `qwen3.5:4b-q4_K_M` for observer experiments only

Prepare this repository:

```bash
uv sync
```

If necessary, install the local model and start Ollama in a separate terminal:

```bash
ollama pull qwen3.5:4b-q4_K_M
ollama serve
```

If the Ollama service is already active, do not launch another server. The GUI and headless simulation work without Ollama when no observer is selected.

## Run the simulation

### Interactive mode, without an observer

From **this repository's directory**:

```bash
uv run solara run app.py
```

Open the URL printed by Solara (normally `http://localhost:8765`). Edit the parameters and select **Reset** to apply them to a new simulation run.

### Interactive mode, with passive LLM observation

Start exactly one observation mode:

```bash
# Block sampling: snapshots every 10 steps; five per batch
OBSERVATION_LISTENER=block uv run solara run app.py

# Continuous sampling: capture every step; 5–6 consecutive frames per batch
OBSERVATION_LISTENER=continuous uv run solara run app.py
```

The `OBSERVATION_LISTENER` environment variable is read at application startup. Restart Solara when switching modes. The original system prompt is preserved in `observer_prompt.py`.

### Headless, repeatable run

```bash
uv run python simulate.py --seed 42 --steps 3000 --out runs/seed42
```

`runs/seed42/observations.jsonl` contains externally visible state. `runs/seed42/metrics.jsonl` contains `ratio_happy` for ground-truth evaluation. **Headless simulation does not automatically invoke the LLM.** It may end before the requested step limit if the environment reports completion.

## Observe, stop, and resume

Open a second terminal **in this repository's directory** while Solara runs.

| Action | Block listener | Continuous listener |
| --- | --- | --- |
| Check status | `uv run python silent_listener/silent_listenr.py --status` | `uv run python continuous_listener/conutinuous_silent_listener.py --status` |
| Live monitor | `uv run python silent_listener/silent_listenr.py --watch` | `uv run python continuous_listener/conutinuous_silent_listener.py --watch` |
| Graceful pause | `uv run python silent_listener/silent_listenr.py --stop` | `uv run python continuous_listener/conutinuous_silent_listener.py --stop` |
| Immediate pause | `uv run python silent_listener/silent_listenr.py --stop-now` | `uv run python continuous_listener/conutinuous_silent_listener.py --stop-now` |
| Resume live | `uv run python silent_listener/silent_listenr.py --resume` | `uv run python continuous_listener/conutinuous_silent_listener.py --resume` |
| Finish captured backlog | `uv run python silent_listener/silent_listenr.py --finish` | `uv run python continuous_listener/conutinuous_silent_listener.py --finish` |
| Resume offline | `uv run python silent_listener/silent_listenr.py --resume-offline` | `uv run python continuous_listener/conutinuous_silent_listener.py --resume-offline` |

`--stop` waits for the current inference call to complete; `--stop-now` interrupts it and preserves the uncommitted observations for retry. **Confirm status `PAUSED` before closing Solara.** `--resume` requires the original Solara process; `--resume-offline` runs independently after it has exited and uses only already captured observations. Add `--session PATH` to select a specific checkpoint.

The listener processes successive blocks using a **4,096-token reasoning phase** (`think=True`) followed, if needed, by a **1,536-token JSON consolidation phase** (`think=False`), with an **8,192-token context**. The output JSON is validated before the batch is marked as processed. Ollama must be running during inference.

## Logs and checkpoints

Each mode has an independent logging directory:

```text
silent_listener/logs/17Nov26_09-00-00/
continuous_listener/logs/17Nov26_09-00-00/
    observations.jsonl
    events.jsonl
    thinking.log
    decisions.jsonl
    progress.log
    checkpoint.json
    status.json
    rules.json         # appears after completion
```

Timestamps use the exact format **`17Nov26 09:00:00`**; session directories use `17Nov26_09-00-00`. The observer retains all captured snapshots on disk but limits the LLM's input to **40 agents per snapshot**. It never sends evaluator-only numerical metrics to the LLM. Log data and checkpoints are ignored by Git.

## MultiVeStA-oriented integration

`adapter.py` provides a Python-side `SimulationAdapter` with `reset(seed)`, `next()`, `eval(observable)` and `state()`.

Supported evaluator observables: `step`, `population`, `ratio_happy`, `moves_last_step`, `total_moves`, `minority_fraction`, `converged`.

To interact with the model over a line-oriented subprocess interface:

```bash
uv run python -u bridge.py
```

Send one JSON command per line:

```json
{"cmd":"reset","seed":42}
{"cmd":"next"}
{"cmd":"eval","observable":"ratio_happy"}
{"cmd":"state"}
```

`bridge.py` is a **Python-side preparation for MultiVeStA**, not a completed integration: a Java-side adapter still needs to be implemented. Keep evaluation observables separate from LLM-visible observations.

## Validation and research use

```bash
uv run --with pytest pytest -q
```

For reproducible comparisons, record the seed, initial configuration, number of agents, sampling mode, observed steps, model tag, token limits, and observer logs. Evaluate rule correctness against the **source-code ground truth**, not against Qwen's self-reported confidence. Rule-scoring and quantitative benchmark reporting are planned rather than implemented.

**Methodological note.** This repository is named `shelling-observation` by design; the model is spelled **Schelling**. The model stops when all agents are satisfied, possibly before step 3,000. The A/B labels are observational features, not privileged knowledge of the decision rule.

## Repository map

```text
shelling-observation/
├── app.py                     # Solara UI
├── agents.py / model.py       # Mesa simulation
├── simulate.py                # Headless runner
├── adapter.py / bridge.py     # External simulator interface
├── observer_core.py           # Shared observer engine
├── observer_prompt.py         # Original prompt
├── silent_listener/           # Block-based observer and its logs
├── continuous_listener/       # Step-by-step observer and its logs
├── tests/
├── requirements.txt
├── pyproject.toml
└── .gitignore
```

## Further reading

- [Mesa documentation](https://mesa.readthedocs.io/)
- [Mesa Schelling example](https://mesa.readthedocs.io/v3.5.2/examples/basic/schelling.html)
- [MultiVeStA](https://github.com/andrea-vandin/MultiVeStA)
- [Ollama](https://ollama.com/)

---

*Part of **Comfortably Dumb** — studying what an LLM can infer when it can only watch.*
