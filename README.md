# Comfortably Dumb: *How an Ignorant External LLM Learns by Simply Watching Agents*

**A reproducible research testbed for passive rule discovery in agent-based systems.**

*Python 3.12+ · Mesa 3.5.2 · Solara · local Ollama inference · MultiVeStA-oriented interfaces*

---

## Overview

Can a language model infer how an unfamiliar system works **without seeing its source code, receiving its rules, or acting on its agents**?

**Comfortably Dumb** explores that question through two independent agent-based environments implemented in [Mesa](https://mesa.readthedocs.io/). A locally running LLM watches successive observations, develops hypotheses, records evidence and uncertainty, and attempts to reconstruct the hidden mechanisms that generate the observed behavior.

The LLM is an **external, passive observer**. It does not control the simulation, receive its parameters, or inspect the underlying agent implementations. Its evolving hypotheses are preserved between inference rounds; its model weights are **not** updated. In this repository, *learning* refers to incremental inference from observations, not neural-network training.

The two environments are deliberately different:

| Environment | Underlying dynamics | What the observer sees | What it must infer |
| --- | --- | --- | --- |
| **[Boids Observation](boids-observation/)** | Continuous-space collective motion | Agent identities, 2D positions, time | Local movement interactions and environmental constraints |
| **[Schelling Observation](shelling-observation/)** | Discrete-grid residential sorting | Agent identities, grid positions, anonymous groups A/B, time | Relocation decisions and the relationship between neighborhood composition and movement |

> **Naming:** The directory is `shelling-observation` (as specified for the project). The scientific model is **Schelling**.

## Repository structure

```text
mesa-observation-projects/
├── README.md
├── boids-observation/
│   ├── app.py                     # Interactive Mesa / Solara application
│   ├── model.py                   # Boids simulation
│   ├── agents.py                  # Agent behavior
│   ├── simulate.py                # Deterministic headless runner
│   ├── adapter.py                 # reset / next / eval interface
│   ├── bridge.py                  # JSON Lines subprocess interface
│   ├── observer_core.py          # Shared inference and checkpoint engine
│   ├── observer_prompt.py        # Scientific prompt
│   ├── silent_listener/
│   │   └── silent_listenr.py      # Block-sampled observer
│   ├── continuous_listener/
│   │   └── conutinuous_silent_listener.py
│   ├── tests/
│   ├── pyproject.toml
│   └── .gitignore
└── shelling-observation/
    └── ...                        # Same standalone project layout
```

Each environment can be published and installed as a **separate GitHub repository**. Generated data, checkpoints, inference logs, local environments, secrets, and model weights are excluded by each project's `.gitignore`.

## Quick start

### 1. Prepare the software

You need **Python 3.12 or later** and preferably [`uv`](https://docs.astral.sh/uv/). The project declares Mesa 3.5.2 and its visualization dependencies in `pyproject.toml`.

For LLM experiments, also install [Ollama](https://ollama.com/) and make the configured local model available:

```bash
ollama pull qwen3.5:4b-q4_K_M
ollama serve
```

Run `ollama serve` in a separate terminal **only if the Ollama service is not already running**. The applications can be explored without Ollama when observation is disabled.

### 2. Choose an environment and launch its GUI

Run one project at a time from **its own directory**:

```bash
cd boids-observation
uv sync
uv run solara run app.py
```

Or, for Schelling:

```bash
cd shelling-observation
uv sync
uv run solara run app.py
```

Open the local URL printed by Solara (normally `http://localhost:8765`). Adjust the simulation controls and use **Reset** to instantiate a new run with the selected parameters.

By default, **no LLM listener is enabled**.

### 3. Enable exactly one passive observer

From the chosen project's directory, launch **one** of these modes:

```bash
# Block-sampled observation: five snapshots, 10 simulation steps apart
OBSERVATION_LISTENER=block uv run solara run app.py

# Continuous observation: capture every simulation step
OBSERVATION_LISTENER=continuous uv run solara run app.py
```

Do not run both listener modes against the same simulation. The environment variable is read when `app.py` starts; restart the Solara process to change modes.

| Property | Block listener | Continuous listener |
| --- | --- | --- |
| Capture interval | Every 10 steps | Every step |
| Normal inference batch | 5 snapshots / 50 simulated steps | 5–6 sequential snapshots |
| Persistent observations | Yes | Yes |
| Local reasoning + JSON consolidation | Yes | Yes |
| Checkpoint and offline resume | Yes | Yes |
| Changes Mesa agent behavior | **No** | **No** |

The inference engine uses the original scientific prompt, `qwen3.5:4b-q4_K_M`, an **8,192-token context**, a **4,096-token reasoning budget**, and a separate **1,536-token JSON budget**. If the reasoning generation reaches its limit, the engine can still attempt structured consolidation. Inference runs separately from Mesa's stepping loop.

**Visibility limit:** the LLM receives data for at most **40 agents per snapshot**, even when the simulation contains more. The full captured population is retained on disk. For Schelling, the visible observations include anonymous group labels A/B; this difference from the original coordinates-only prompt must be acknowledged in experimental reports.

### 4. Inspect progress and control an experiment

Open a **second terminal** in the same project directory. For the block listener:

```bash
uv run python silent_listener/silent_listenr.py --status
uv run python silent_listener/silent_listenr.py --watch
uv run python silent_listener/silent_listenr.py --stop
uv run python silent_listener/silent_listenr.py --stop-now
uv run python silent_listener/silent_listenr.py --resume
uv run python silent_listener/silent_listenr.py --finish
```

For the continuous listener, replace the command path with:

```text
continuous_listener/conutinuous_silent_listener.py
```

Control semantics:

| Command | Behavior |
| --- | --- |
| `--status` | Print the latest recorded state |
| `--watch` | Refresh the state every three seconds |
| `--stop` | Complete the active Ollama call, then pause and checkpoint |
| `--stop-now` | Interrupt the active call, pause and checkpoint; retry the uncommitted batch later |
| `--resume` | Resume the paused observer while its original Solara process is still alive |
| `--finish` | Finish after the observations already captured have been processed; pause the simulator first |
| `--resume-offline` | Resume from an existing checkpoint **after Solara has exited**, processing stored observations only |

For a safe shutdown: request STOP, check that the status reports `PAUSED`, **then** close Solara. To continue analysis later without restarting Mesa:

```bash
# Run from the same project directory; uses that mode's latest checkpoint
uv run python silent_listener/silent_listenr.py --resume-offline
# or
uv run python continuous_listener/conutinuous_silent_listener.py --resume-offline
```

Use `--session PATH` if you need to resume a particular session instead of the latest one. Ollama must be available for the LLM to continue. Offline resume does **not** advance the simulation: it processes observations already saved.

### 5. Locate your data

Each listener stores its own timestamped sessions:

```text
silent_listener/logs/17Nov26_09-00-00/
continuous_listener/logs/17Nov26_09-00-00/
    observations.jsonl       # Captured agent states
    events.jsonl             # Lifecycle and inference events
    thinking.log             # Readable streamed reasoning
    decisions.jsonl          # Validated structured answers by round
    progress.log             # Human-readable activity
    checkpoint.json          # Resumable inference state
    status.json              # Current phase and backlog
    rules.json               # Final report, when available
```

Timestamps in records and status messages use **`17Nov26 09:00:00`**; session directory names replace the time colons with hyphens. Session data are intentionally not committed to Git.

The observer can display phases such as `COLLECTING`, `REASONING`, `WRITING_JSON`, `VALIDATING`, `ROUND_COMPLETED`, `PAUSED` and `FINISHED`. A *simulation step* is not the same as an *inference round*: a round advances only after a validated answer is saved.

## Reproducible runs without a GUI

Each project offers a headless Mesa runner:

```bash
cd boids-observation  # or shelling-observation
uv run python simulate.py --seed 42 --steps 3000 --out runs/seed42
```

This produces `observations.jsonl` (externally visible state) and `metrics.jsonl` (ground-truth evaluation measurements). **The headless runner does not itself invoke the LLM.** Schelling may terminate earlier if all agents satisfy its stopping condition.

Keep the random seed, initial conditions, agent population, sampling policy, LLM checkpoint, and inference parameters fixed when comparing experiments.

## Preparing for MultiVeStA

The simulation interfaces are deliberately separated from visualization and LLM inference. Each `SimulationAdapter` exposes:

```python
reset(seed)
next()
eval(observable)
state()
```

A JSON Lines subprocess endpoint is provided:

```bash
uv run python -u bridge.py
```

It accepts one JSON command per line, for example:

```json
{"cmd":"reset","seed":42}
{"cmd":"next"}
{"cmd":"eval","observable":"polarization"}
{"cmd":"state"}
```

Use `polarization` for Boids or `ratio_happy` for Schelling. **This is a Python-side integration point, not a completed MultiVeStA integration**; a corresponding Java-side adapter remains to be implemented. Metrics returned by `eval()` belong to the evaluator, not the blind LLM observer.

## Research workflow and evaluation

The intended experimental sequence is:

1. **Specify ground truth:** document the underlying mechanisms and initialization parameters independently of the LLM.
2. **Generate observations:** run Mesa with a recorded seed and a single listener mode.
3. **Collect hypotheses:** retain the raw thinking stream, validated JSON answers, checkpoints, and timing/token metadata.
4. **Assess discovery:** annotate which rules were identified, which were omitted, and which were invented.
5. **Compare conditions:** repeat across seeds, environments, sampling policies, and model configurations.

Promising evaluation measures include **rule precision / recall / F1**, **step of first supported discovery**, **hypothesis persistence**, **token cost per correctly recovered rule**, **JSON completion rate**, and **confidence calibration**. These are **proposed analyses, not an automated evaluation suite already included** in this release.

**Methodological boundaries:** a plausible explanation is not proof of causal identification; distinct mechanisms may produce observationally similar traces. Self-reported confidence must not be treated as ground-truth accuracy. The original common prompt is deliberately preserved, although the Schelling payload contains visible A/B group labels in addition to coordinates. Keep these distinctions explicit in any publication.

## Tests and development

Within either environment:

```bash
uv run --with pytest pytest -q
```

Modify the simulations and observers independently; neither listener should alter `model.step()` outcomes beyond reading and recording the completed state. Validate changes with fixed-seed runs and tests before comparing model behavior.

## Project status

**Implemented:** two independent Mesa environments; interactive and headless execution; passive block and continuous observation; local Ollama inference; JSON reasoning consolidation; progress monitoring; stop/checkpoint/resume; Python-side `reset / next / eval` bridge.

**Planned:** systematic rule-discovery scoring, experimental baselines, quantitative benchmark reporting, and the Java-side MultiVeStA adapter.

## References

- [Mesa — agent-based modeling in Python](https://mesa.readthedocs.io/)
- [Mesa Boids example](https://mesa.readthedocs.io/v3.5.2/examples/basic/boid_flockers.html)
- [Mesa Schelling example](https://mesa.readthedocs.io/v3.5.2/examples/basic/schelling.html)
- [MultiVeStA](https://github.com/andrea-vandin/MultiVeStA)
- [Ollama](https://ollama.com/)

---

*Comfortably Dumb examines whether rule discovery can emerge from observation alone—and makes the evidence, limitations, and computational costs inspectable.*
