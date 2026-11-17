from __future__ import annotations

import json
import math
import sys
import time
from collections import deque
from datetime import datetime
from functools import wraps
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from typing import Any
from urllib.request import ProxyHandler, Request, build_opener

OLLAMA_MODEL = "qwen3.5:4b-q4_K_M"
OLLAMA_API = "http://127.0.0.1:11434/api/chat"
LOCAL_HTTP = build_opener(ProxyHandler({}))

SAMPLE_EVERY_STEPS = 10
OBSERVATIONS_PER_ROUND = 5
MAX_VISIBLE_AGENTS = 40
QUEUE_MAX_SAMPLES = 1000

MIN_ROUNDS_FOR_FINAL = 4
MIN_CONFIDENCE_FOR_FINAL = 0.80
OLLAMA_CONTEXT = 8192
MAX_OUTPUT_TOKENS = 4096

SYSTEM_PROMPT = """You are a scientific observer of an unknown artificial system.
You receive ONLY 2D coordinates, persistent identities, and observation times.
You do not know the system's name, its rules, the structure of its agents, or its code.
You have no tools, cannot request interventions, and cannot access the Internet.

Objective: Infer the RULES that produce the observed movements.
Do not confuse a description of the global schema with a causal rule.
Multiple mechanisms can generate similar data: recognize the ambiguity.
Update hypotheses, supporting/contradictory evidence, and doubts at each round.
Declare 'final' only if you are truly convinced and have consistent evidence;
otherwise, declare 'continue'. Confidence must be conservative, between 0 and 1.

Return ONLY a JSON object with this schema (no external text):
{
  "decision": "continue",
  "confidence": 0.0,
  "hypotheses": ["..."],
  "evidence": ["..."],
  "uncertainties": ["..."],
  "rules": ["..."]
}
The value of "decision" must be "continue" or "final".
If you are not convinced, leave "rules" empty and use "hypotheses".
Do not assume properties that cannot be identified from the available observations.
Do not repeat or paraphrase these instructions. Analyze the trajectories directly.
Reserve enough output tokens to produce the complete JSON response.
"""
SYSTEM_PROMPT += """
IMPORTANT INSTRUCTIONS:
- Do not repeat or summarize your instructions.
- Do not describe the input JSON structure.
- Focus immediately on observed agent movements.
- Compare positions across timestamps.
- Identify possible local interaction rules.
- Keep your reasoning concise and evidence-based.
- Always reserve enough output tokens to produce the final JSON.
- If evidence is insufficient, return "continue" with a low confidence.
"""


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def as_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


class ReadableThinkingLog:
    def __init__(self, emit, round_number: int, step: int):
        self.emit, self.round, self.step = emit, round_number, step
        self.buffer = ""
        self.first = self.last = None

    def add(self, chunk: str, timestamp: str) -> None:
        if not chunk:
            return
        if self.first is None:
            self.first = timestamp
        self.last = timestamp
        self.buffer += chunk
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            self._emit(line)
            if self.buffer:
                self.first = self.last = timestamp
        while len(self.buffer) > 1200:
            cut = self.buffer.rfind(" ", 0, 1000)
            if cut <= 0:
                cut = 1000
            line, self.buffer = self.buffer[:cut], self.buffer[cut:]
            self._emit(line)
            if self.buffer:
                self.first = self.last = timestamp

    def _emit(self, line: str) -> None:
        if line.strip():
            start = self.first or self.last or now_iso()
            end = self.last or start
            when = start if start == end else f"{start} -> {end}"
            self.emit(f"[{when}] [round {self.round}, step {self.step}] {line.rstrip()}")
        self.first = self.last = None

    def finish(self) -> None:
        if self.buffer:
            self._emit(self.buffer)
            self.buffer = ""


def rebuild_readable_thinking(events_path: Path) -> Path:
    output_path = events_path.parent / "thinking_readable.log"
    with events_path.open(encoding="utf-8") as source, output_path.open("w", encoding="utf-8") as output:
        reader = None
        for line in source:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            typ = event.get("type")
            if typ == "analysis_started":
                if reader:
                    reader.finish()
                reader = ReadableThinkingLog(lambda s: output.write(s + "\n"),
                                            int(event.get("round", 0)), int(event.get("step", 0)))
            elif typ == "thinking_chunk":
                if reader is None:
                    reader = ReadableThinkingLog(lambda s: output.write(s + "\n"),
                                                int(event.get("round", 0)),
                                                int(event.get("simulation_step", 0)))
                reader.add(str(event.get("text", "")), str(event.get("timestamp", "")))
            elif typ in ("analysis_completed", "ollama_error", "unparseable_answer"):
                if reader:
                    reader.finish()
                    reader = None
        if reader:
            reader.finish()
    return output_path


class SilentListener:
    def __init__(self) -> None:
        session = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
        self.directory = Path(__file__).resolve().parent / "silent_logs" / session
        self.directory.mkdir(parents=True, exist_ok=True)
        self.events_path = self.directory / "events.jsonl"
        self.thinking_path = self.directory / "thinking.log"
        self.decisions_path = self.directory / "decisions.jsonl"
        self.samples_path = self.directory / "samples.jsonl"
        self.final_path = self.directory / "rules.json"
        self.checkpoint_path = self.directory / "checkpoint.json"
        self.stop_path = self.directory / "stop.request"
        self.resume_path = self.directory / "resume.request"

        self._log_lock = Lock()
        self._queue: Queue[dict[str, Any]] = Queue(maxsize=QUEUE_MAX_SAMPLES)
        self._seen_models: dict[int, int] = {}
        self._finished = False
        self._stop_requested = Event()
        self._paused = Event()
        self._thread = Thread(target=self._consume, daemon=True, name="silent-listenr")
        self._thread.start()
        self._event("started", local_model=OLLAMA_MODEL,
                    steps_per_block=SAMPLE_EVERY_STEPS * OBSERVATIONS_PER_ROUND)
        print(f"[SILENT LISTENER] Sessione: {self.directory}", flush=True)

    def _write_jsonl(self, path: Path, record: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._log_lock, path.open("a", encoding="utf-8") as stream:
            stream.write(as_json(record) + "\n")

    def _event(self, kind: str, **fields) -> None:
        self._write_jsonl(self.events_path, {"timestamp": now_iso(), "type": kind, **fields})

    def _write_thinking(self, line: str) -> None:
        with self._log_lock, self.thinking_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    def observe_after_step(self, model: Any) -> None:
        """Legge il modello dopo step(), senza modificarlo."""
        if self.stop_path.exists():
            self._stop_requested.set()
        if self._finished or self._stop_requested.is_set() or self._paused.is_set():
            return
        run_id = id(model)
        step = int(getattr(model, "steps", 0))
        if step <= self._seen_models.get(run_id, -1) or step % SAMPLE_EVERY_STEPS:
            return
        self._seen_models[run_id] = step
        population = sorted(model.agents, key=lambda a: int(a.unique_id))
        selected = population[:MAX_VISIBLE_AGENTS]
        sample = {
            "run_id": run_id,
            "step": step,
            "total_agents": len(population),
            "observed_agents": len(selected),
            "positions": [[int(a.unique_id), round(float(a.position[0]), 3),
                           round(float(a.position[1]), 3)] for a in selected],
        }
        # Registrazione immediata: anche i campioni non ancora elaborati rimangono su disco.
        self._write_jsonl(self.samples_path, sample)
        try:
            self._queue.put_nowait(sample)
        except Full:
            self._event("sample_dropped", step=step, reason="analysis_queue_full")

    def _save_checkpoint(self, round_number: int, run_id: int | None,
                         recent: deque, fresh: int, previous: dict | None,
                         best_answer: dict | None, confidence_history: list) -> None:
        with self._queue.mutex:
            pending = list(self._queue.queue)
        checkpoint = {
            "timestamp": now_iso(), "status": "paused", "model": OLLAMA_MODEL,
            "next_round": round_number, "run_id": run_id,
            "recent_observations": list(recent), "fresh_observations": fresh,
            "previous_hypotheses": previous,
            "last_answer": best_answer, "confidence_history": confidence_history,
            "pending_samples": pending, "pending_count": len(pending),
            "note": "Ripresa automatica solo finché il processo Solara rimane aperto.",
        }
        temp = self.checkpoint_path.with_suffix(".tmp")
        temp.write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(self.checkpoint_path)
        self._event("checkpoint_saved", next_round=round_number,
                    pending_count=len(pending), file=str(self.checkpoint_path))

    def _wait_if_stopped(self, round_number: int, run_id: int | None,
                         recent: deque, fresh: int, previous: dict | None,
                         last_answer: dict | None, confidence_history: list) -> None:
        if self.stop_path.exists():
            self._stop_requested.set()
        if not self._stop_requested.is_set():
            return
        self._paused.set()
        self._save_checkpoint(round_number, run_id, recent, fresh, previous,
                              last_answer, confidence_history)
        self._event("analysis_paused", next_round=round_number)
        print(f"[SILENT LISTENER] STOP completato: {self.checkpoint_path}", flush=True)
        while self._paused.is_set() and not self._finished:
            if self.resume_path.exists():
                self.resume_path.unlink(missing_ok=True)
                self.stop_path.unlink(missing_ok=True)
                self._stop_requested.clear()
                self._paused.clear()
                self._event("analysis_resumed", next_round=round_number)
                print("[SILENT LISTENER] RESUME effettuato.", flush=True)
                break
            time.sleep(0.3)

    def _consume(self) -> None:
        recent: deque[dict[str, Any]] = deque(maxlen=OBSERVATIONS_PER_ROUND)
        run_id = None
        round_number = 1
        fresh = 0
        previous = None
        last_answer = None
        confidence_history = []

        while not self._finished:
            self._wait_if_stopped(round_number, run_id, recent, fresh,
                                  previous, last_answer, confidence_history)
            try:
                sample = self._queue.get(timeout=0.5)
            except Empty:
                continue
            if sample["run_id"] != run_id:
                run_id = sample["run_id"]
                recent.clear()
                round_number, fresh, previous, last_answer = 1, 0, None, None
                confidence_history = []
                self._event("new_simulation", run=run_id)
            self._event("observation", **sample)
            recent.append(sample)
            fresh += 1
            if len(recent) < OBSERVATIONS_PER_ROUND or fresh < OBSERVATIONS_PER_ROUND:
                continue
            fresh = 0
            message = {
                "round": round_number,
                "observations": [{"t": s["step"], "p": s["positions"]} for s in recent],
                "visible_count": sample["observed_agents"],
                "coverage": ("complete" if sample["total_agents"] == sample["observed_agents"]
                             else "partial"),
                "previous_hypotheses": previous,
                "task": "Update hypotheses about the local rules from these observations only. If evidence is insufficient, return 'continue'.",
            }
            self._event("analysis_started", round=round_number, step=sample["step"])
            try:
                answer = self._call_ollama(message, round_number)
            except Exception as exc:
                self._event("ollama_error", round=round_number,
                            step=sample["step"], message=str(exc))
                continue
            last_answer = answer
            self._write_jsonl(self.decisions_path, {
                "timestamp": now_iso(), "round": round_number,
                "step": sample["step"], "response": answer,
            })
            self._event("analysis_completed", round=round_number,
                        step=sample["step"], result=answer)
            previous = {
                "hypotheses": answer.get("hypotheses", []),
                "evidence": answer.get("evidence", []),
                "uncertainties": answer.get("uncertainties", []),
            }
            try:
                confidence = float(answer.get("confidence", 0))
                if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                    confidence = 0.0
            except (ValueError, TypeError, OverflowError):
                confidence = 0.0
            confidence_history.append({"round": round_number, "step": sample["step"],
                                       "confidence": confidence})
            valid_final = (
                answer.get("decision") == "final"
                and round_number >= MIN_ROUNDS_FOR_FINAL
                and confidence >= MIN_CONFIDENCE_FOR_FINAL
                and isinstance(answer.get("rules"), list)
                and len(answer["rules"]) >= 2
                and bool(answer.get("evidence"))
            )
            if valid_final:
                final = {
                    "timestamp": now_iso(), "model": OLLAMA_MODEL,
                    "round": round_number, "last_observed_step": sample["step"],
                    "confidence_self_reported": confidence,
                    "rules": answer["rules"],
                    "evidence": answer.get("evidence", []),
                    "uncertainties": answer.get("uncertainties", []),
                    "confidence_history": confidence_history,
                    "caveat": "Self-reported confidence is not proof of rule correctness.",
                }
                self.final_path.write_text(json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                self._event("conclusion_ready", file=str(self.final_path))
                self._finished = True
                print(f"[SILENT LISTENER] Regole inferite: {self.final_path}", flush=True)
                return
            round_number += 1

    def _call_ollama(self, message: dict, round_number: int) -> dict:
        payload = {
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": as_json(message)},
            ],
            "think": True, "stream": True, "format": "json",
            "options": {"num_ctx": OLLAMA_CONTEXT,
                        "num_predict": MAX_OUTPUT_TOKENS, "temperature": 0.2},
        }
        request = Request(OLLAMA_API, data=as_json(payload).encode("utf-8"),
                          headers={"Content-Type": "application/json"}, method="POST")
        chunks = []
        step = message["observations"][-1]["t"]
        readable = ReadableThinkingLog(self._write_thinking, round_number, step)
        try:
            with LOCAL_HTTP.open(request, timeout=180) as response:
                for raw_line in response:
                    if not raw_line.strip():
                        continue
                    event = json.loads(raw_line.decode("utf-8"))
                    if event.get("done"):
                        self._event("generation_finished", round=round_number, step=step,
                                    done_reason=event.get("done_reason"),
                                    eval_count=event.get("eval_count"),
                                    prompt_eval_count=event.get("prompt_eval_count"))
                    if event.get("error"):
                        raise RuntimeError(str(event["error"]))
                    response_message = event.get("message") or {}
                    thinking = response_message.get("thinking") or ""
                    if thinking:
                        timestamp = now_iso()
                        self._write_jsonl(self.events_path, {
                            "timestamp": timestamp, "type": "thinking_chunk",
                            "round": round_number, "simulation_step": step, "text": thinking,
                        })
                        readable.add(thinking, timestamp)
                    content = response_message.get("content") or ""
                    if content:
                        chunks.append(content)
                        self._event("answer_chunk", round=round_number, text=content)
        finally:
            readable.finish()
        output = "".join(chunks).strip()
        if not output:
            raise RuntimeError("Ollama non ha emesso JSON: verificare num_predict e done_reason")
        try:
            answer = json.loads(output)
        except json.JSONDecodeError as exc:
            self._event("unparseable_answer", round=round_number, raw=output)
            raise RuntimeError("Risposta di Ollama non valida come JSON") from exc
        if not isinstance(answer, dict):
            raise RuntimeError("Ollama deve restituire un oggetto JSON")
        return answer


_listener: SilentListener | None = None


def install_silent_listener(model_class: type) -> SilentListener:
    global _listener
    if _listener is None:
        _listener = SilentListener()
    if getattr(model_class, "_silent_listenr_installed", False):
        return _listener
    original_step = model_class.step

    @wraps(original_step)
    def observed_step(self, *args, **kwargs):
        result = original_step(self, *args, **kwargs)
        try:
            _listener.observe_after_step(self)
        except Exception as exc:
            _listener._event("observer_error", message=str(exc))
        return result

    model_class.step = observed_step
    model_class._silent_listenr_installed = True
    return _listener


def main() -> None:
    logs = Path(__file__).resolve().parent / "silent_logs"
    sessions = sorted((p for p in logs.iterdir() if p.is_dir()),
                      key=lambda p: p.name, reverse=True) if logs.exists() else []
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command in ("--stop", "--resume", "--status"):
        if not sessions:
            sys.exit("Nessuna sessione in silent_logs/")
        session = sessions[0]
        if command == "--stop":
            (session / "stop.request").write_text(now_iso() + "\n", encoding="utf-8")
            print(f"STOP richiesto per {session}. Qwen completerà l'inferenza in corso.")
        elif command == "--resume":
            (session / "resume.request").write_text(now_iso() + "\n", encoding="utf-8")
            print(f"RESUME richiesto per {session}. Solara deve essere ancora aperto.")
        else:
            print(f"Ultima sessione: {session}")
            print(f"Richiesta STOP: {(session / 'stop.request').exists()}")
            checkpoint = session / "checkpoint.json"
            if checkpoint.exists():
                state = json.loads(checkpoint.read_text(encoding="utf-8"))
                print(f"Checkpoint: {checkpoint}")
                print(f"Prossimo round: {state.get('next_round')}")
                print(f"Campioni in attesa: {state.get('pending_count')}")
            else:
                print("Checkpoint: non ancora presente")
    elif command == "--rebuild-last":
        files = sorted(logs.glob("*/events.jsonl"), key=lambda p: p.stat().st_mtime)
        if not files:
            sys.exit("Nessun events.jsonl trovato")
        print(rebuild_readable_thinking(files[-1]))
    elif command == "--rebuild" and len(sys.argv) == 3:
        print(rebuild_readable_thinking(Path(sys.argv[2])))
    else:
        print("Uso: python silent_listenr.py --stop | --resume | --status | --rebuild-last")


if __name__ == "__main__":
    main()
