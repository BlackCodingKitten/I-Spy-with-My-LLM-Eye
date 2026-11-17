# LLM observer (Boids / Schelling)

From the environment directory, activate the existing virtualenv and run:

```bash
OBSERVATION_LISTENER=block solara run app.py
```

Or use `OBSERVATION_LISTENER=continuous`. Do not activate both simultaneously.

CLI (from environment directory):

```bash
python -m llm_observer_src.silent_listener.silent_listenr --watch
python -m llm_observer_src.silent_listener.silent_listenr --stop
python -m llm_observer_src.silent_listener.silent_listenr --resume
python -m llm_observer_src.silent_listener.silent_listenr --resume-offline
python -m llm_observer_src.silent_listener.silent_listenr --finish
```

Replace `silent_listener.silent_listenr` with `continuous_listener.conutinuous_silent_listener` for continuous mode.

Outputs in `llm_observer_src/<listener>/logs/<session>/`: `monitor.log`, `rule_history.jsonl`, `decisions.jsonl`, `observations.jsonl`, `thinking.log`, `checkpoint.json`, `status.json`, `rules.json`.

`--stop` pauses after current inference; `--resume` continues while Solara is alive; `--resume-offline` processes saved observations only. `--finish` requests finalization after processing saved data. No simulation is started by CLI.
