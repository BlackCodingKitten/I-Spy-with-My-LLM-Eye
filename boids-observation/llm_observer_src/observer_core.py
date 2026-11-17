"""Read-only Mesa observation and resumable local Ollama inference.

No Mesa dependency is imported here; each environment supplies model.observe().
Two independent modes share this implementation but keep distinct directories.
"""

from __future__ import annotations

import argparse
import fcntl
import http.client
import json
import math
import os
import socket
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4
from weakref import WeakKeyDictionary

from llm_observer_src.observer_prompt import PROMPT

ROOT = Path(__file__).resolve().parent
MONTHS = ('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec')
MODEL_NAME = 'qwen3.5:4b-q4_K_M'
OLLAMA_HOST = '127.0.0.1'
OLLAMA_PORT = 11434
OLLAMA_CONTEXT = 8192
REASONING_TOKENS = 4096
JSON_TOKENS = 4096
JSON_RETRIES = 3
MAX_REASONING_CHARS = 16000
OLLAMA_TIMEOUT = 300
IDLE_FLUSH_SECONDS = 2.0
MAX_VISIBLE_AGENTS = 40
MAX_HYPOTHESIS_HISTORY = 1000000
END_STEP = 3000

MODES = {
    'block': {'interval': 10, 'frames': 5, 'minimum': 5},
    'continuous': {'interval': 1, 'frames': 6, 'minimum': 5},
}


def timestamp() -> str:
    """Exact user-facing timestamp: 17Nov26 09:00:00."""
    t = datetime.now().astimezone()
    return f'{t.day:02d}{MONTHS[t.month-1]}{t.year % 100:02d} {t:%H:%M:%S}'


def session_name() -> str:
    return timestamp().replace(' ', '_').replace(':', '-')


def encode(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def latest_session(mode: str) -> Path:
    base = ROOT / ('silent_listener' if mode == 'block' else 'continuous_listener') / 'logs'
    sessions = sorted((p for p in base.glob('*') if (p / 'checkpoint.json').exists()),
                      key=lambda p: p.stat().st_mtime, reverse=True)
    if not sessions:
        raise FileNotFoundError(f'Non ci sono checkpoint in {base}')
    return sessions[0]


class Interrupted(Exception):
    """User-requested interruption of an in-flight Ollama response."""


class ThinkingLines:
    def __init__(self, emit, round_number: int, last_step: int):
        self.emit = emit
        self.round_number = round_number
        self.last_step = last_step
        self.buffer = ''

    def add(self, chunk: str) -> None:
        self.buffer += chunk
        while '\n' in self.buffer:
            line, self.buffer = self.buffer.split('\n', 1)
            self._line(line)
        while len(self.buffer) > 1000:
            self._line(self.buffer[:1000])
            self.buffer = self.buffer[1000:]

    def _line(self, line: str) -> None:
        if line.strip():
            self.emit(f'[{timestamp()}] [round {self.round_number}, step {self.last_step}] {line.rstrip()}')

    def finish(self) -> None:
        if self.buffer:
            self._line(self.buffer)
            self.buffer = ''


class Observer:
    """Durable observation cursor, single inference worker, checkpointed history."""

    def __init__(self, mode: str, *, session: Path | None = None, offline: bool = False):
        if mode not in MODES:
            raise ValueError(f'Unknown mode {mode}')
        self.mode = mode
        self.spec = MODES[mode]
        self.offline = offline
        base = ROOT / ('silent_listener' if mode == 'block' else 'continuous_listener') / 'logs'
        base.mkdir(parents=True, exist_ok=True)
        if session is None:
            target = base / session_name()
            index = 2
            while target.exists():
                target = base / f'{session_name()}_{index}'
                index += 1
            self.session = target
        else:
            self.session = Path(session).resolve()
        if offline and not self.session.is_dir():
            raise FileNotFoundError(self.session)
        self.session.mkdir(parents=True, exist_ok=True)

        self.paths = {name: self.session / name for name in (
            'observations.jsonl', 'events.jsonl', 'decisions.jsonl', 'thinking.log',
            'progress.log', 'monitor.log', 'rule_history.jsonl', 'checkpoint.json', 'status.json', 'rules.json',
            'reasoning_pending.json', 'stop.request', 'stop-now.request',
            'resume.request', 'finish.request',
        )}
        for name in ('observations.jsonl', 'events.jsonl', 'decisions.jsonl', 'thinking.log', 'progress.log', 'monitor.log', 'rule_history.jsonl'):
            self.paths[name].touch(exist_ok=True)

        # Only one live worker per checkpoint; lock is released by OS on exit.
        self._worker_lock_file = (self.session / '.worker.lock').open('a+')
        try:
            fcntl.flock(self._worker_lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Sessione già in uso da Solara o da un altro RESUME.') from exc
        self._data_lock = threading.Lock()
        self._log_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._conn_lock = threading.Lock()
        self._connection: http.client.HTTPConnection | None = None
        self._wakeup = threading.Event()
        self._terminate = threading.Event()
        self._runs: WeakKeyDictionary[Any, tuple[str, int]] = WeakKeyDictionary()
        self.active_run: str | None = None
        self.cursor = 0  # byte offset committed only when JSON + checkpoint succeed
        self.round = 1
        self.history: deque[dict] = deque(maxlen=MAX_HYPOTHESIS_HISTORY)
        self.rule_ledger: dict[str, dict] = {}
        self.last_answer: dict | None = None
        self.best_answer: dict | None = None
        self.best_confidence = -1.0
        self.captured_by_run: dict[str, int] = {}
        self.processed_by_run: dict[str, int] = {}
        self.latest_step = 0
        self.last_processed_step = 0
        self.last_capture_at = time.monotonic()
        self.end_step_by_run: dict[str, int] = {}
        self.paused = False
        self.finished = False
        self.phase = 'COLLECTING'
        self.phase_started = time.monotonic()
        self.reasoning_chars = 0
        self.json_chars = 0
        self.total_errors = 0

        if offline:
            self._restore_checkpoint()
            if self.finished:
                raise RuntimeError('Analisi già conclusa: rules.json esistente.')
            self.paused = False
            self.paths['stop.request'].unlink(missing_ok=True)
            self.paths['stop-now.request'].unlink(missing_ok=True)
        else:
            for name in ('stop.request', 'stop-now.request', 'resume.request', 'finish.request'):
                self.paths[name].unlink(missing_ok=True)
            self._checkpoint()
            self._event('listener_started', mode=self.mode, model=MODEL_NAME)
        self._phase('COLLECTING', force=True)
        self._watcher = threading.Thread(target=self._watch_controls, name='observer-controls', daemon=True)
        self._worker = threading.Thread(target=self._worker_loop, name='observer-qwen', daemon=True)
        self._watcher.start()
        self._worker.start()

    def _jsonl(self, name: str, record: dict) -> None:
        with self._log_lock, self.paths[name].open('a', encoding='utf-8') as f:
            f.write(encode(record) + '\n')

    def _text(self, name: str, line: str) -> None:
        with self._log_lock, self.paths[name].open('a', encoding='utf-8') as f:
            f.write(line + '\n')

    def _event(self, event_type: str, **kwargs: Any) -> None:
        self._jsonl('events.jsonl', {'timestamp': timestamp(), 'type': event_type, **kwargs})

    def _phase(self, phase: str, detail: str = '', force: bool = False) -> None:
        if phase != self.phase or force:
            self.phase_started = time.monotonic()
            self.phase = phase
            self._text('progress.log', f'[{timestamp()}] {phase} round={self.round} '
                       f'collected={self.latest_step} processed={self.last_processed_step} {detail}')
            self._text('monitor.log', f'[{timestamp()}] PHASE {phase} round={self.round} collected={self.latest_step} processed={self.last_processed_step} {detail}')
            print(f'[OBSERVER {self.mode}] {phase} round={self.round} '
                  f'collected={self.latest_step} processed={self.last_processed_step} {detail}', flush=True)
        self._status()

    def _status(self) -> None:
        with self._state_lock:
            state = {
                'timestamp': timestamp(), 'mode': self.mode, 'phase': self.phase,
                'phase_seconds': round(time.monotonic() - self.phase_started, 1),
                'round': self.round, 'captured_step': self.latest_step,
                'processed_step': self.last_processed_step,
                'pending_samples': max(0, self.captured_by_run.get(self.active_run or '', 0)
                                       - self.processed_by_run.get(self.active_run or '', 0)),
                'thinking_characters': self.reasoning_chars,
                'json_characters': self.json_chars,
                'errors': self.total_errors, 'global_confidence': (self.last_answer or {}).get('global_confidence'),
                'known_rules': len(self.rule_ledger), 'paused': self.paused,
                'finished': self.finished, 'offline': self.offline,
                'session': str(self.session), 'pid': os.getpid(),
            }
        atomic_json(self.paths['status.json'], state)

    def _checkpoint(self) -> None:
        with self._state_lock:
            state = {
                'version': 1, 'timestamp': timestamp(), 'mode': self.mode,
                'model': MODEL_NAME, 'active_run': self.active_run,
                'committed_offset': self.cursor, 'next_round': self.round,
                'history': list(self.history), 'rule_ledger': self.rule_ledger, 'last_answer': self.last_answer,
                'best_answer': self.best_answer, 'best_confidence': self.best_confidence,
                'captured_by_run': self.captured_by_run,
                'processed_by_run': self.processed_by_run,
                'latest_step': self.latest_step,
                'last_processed_step': self.last_processed_step,
                'end_step_by_run': self.end_step_by_run,
                'finished': self.finished,
            }
        atomic_json(self.paths['checkpoint.json'], state)
        self._event('checkpoint_saved', last_processed_step=state['last_processed_step'],
                    next_round=state['next_round'])

    def _restore_checkpoint(self) -> None:
        with self.paths['checkpoint.json'].open(encoding='utf-8') as f:
            state = json.load(f)
        if state.get('mode') != self.mode or state.get('version') != 1:
            raise ValueError('Checkpoint non compatibile con questo listener.')
        self.active_run = state.get('active_run')
        self.cursor = int(state.get('committed_offset', 0))
        self.round = int(state.get('next_round', 1))
        self.history.extend(state.get('history', []))
        self.rule_ledger = state.get('rule_ledger', {})
        self.last_answer = state.get('last_answer')
        self.best_answer = state.get('best_answer')
        self.best_confidence = float(state.get('best_confidence', -1))
        self.captured_by_run = state.get('captured_by_run', {})
        self.processed_by_run = state.get('processed_by_run', {})
        self.latest_step = int(state.get('latest_step', 0))
        self.last_processed_step = int(state.get('last_processed_step', 0))
        self.end_step_by_run = state.get('end_step_by_run', {})
        self.finished = bool(state.get('finished', False))
        if self.cursor > self.paths['observations.jsonl'].stat().st_size:
            raise ValueError('Il file observations.jsonl è più corto del checkpoint.')
        # The simulation can continue capturing AFTER the last checkpoint.
        # Reconstruct observation counters and terminal markers from durable data.
        captured = {}
        latest = self.latest_step
        with self.paths['observations.jsonl'].open(encoding='utf-8') as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                rid = record['run_id']
                captured[rid] = captured.get(rid, 0) + 1
                if rid == self.active_run:
                    latest = max(latest, int(record['step']))
                    if record.get('simulation_finished'):
                        self.end_step_by_run[rid] = int(record['step'])
        self.captured_by_run = captured
        self.latest_step = latest
        self._event('offline_resumed', next_round=self.round,
                    from_step=self.last_processed_step)

    def observe_after_step(self, model: Any) -> None:
        """Only read model.observe(); do not change any Mesa agent or action."""
        if self.offline or self.finished:
            return
        step = int(model.steps)
        if step < 1:
            return
        ended = not bool(model.running) or step >= END_STEP
        if step % self.spec['interval'] and not ended:
            return

        with self._state_lock:
            info = self._runs.get(model)
            if info is None:
                info = (uuid4().hex, -1)
            run_id, previous_step = info
            if step <= previous_step or run_id in self.end_step_by_run:
                return
            self._runs[model] = (run_id, step)
            new_run = self.active_run != run_id
            if new_run:
                self.active_run = run_id
                self.round = 1
                self.history.clear()
                self.rule_ledger.clear()
                self.last_answer = None
                self.best_answer = None
                self.best_confidence = -1.0
                self.last_processed_step = 0
            if ended:
                self.end_step_by_run[run_id] = step

        observation = model.observe()  # public, LLM-safe model interface
        agents = observation['agents']
        record = {
            'timestamp': timestamp(), 'run_id': run_id, 'step': step,
            'total_agents': len(agents), 'agents': agents,
            'simulation_finished': ended,
        }
        with self._data_lock, self.paths['observations.jsonl'].open('a', encoding='utf-8') as f:
            f.write(encode(record) + '\n')
        with self._state_lock:
            self.captured_by_run[run_id] = self.captured_by_run.get(run_id, 0) + 1
            self.latest_step = step
            self.last_capture_at = time.monotonic()
        if new_run:
            self._event('new_simulation', run_id=run_id, first_step=step)
        if ended:
            self._event('simulation_capture_finished', run_id=run_id, last_step=step)
        self._wakeup.set()

    def _read_batch(self) -> tuple[list[dict], int]:
        """Preserves file order, never skips frames within the active run."""
        frames: list[dict] = []
        cursor = self.cursor
        with self._data_lock:
            limit = self.paths['observations.jsonl'].stat().st_size
            with self.paths['observations.jsonl'].open('rb') as f:
                f.seek(cursor)
                while f.tell() < limit and len(frames) < self.spec['frames']:
                    raw = f.readline()
                    if not raw.endswith(b'\n'):
                        break
                    cursor = f.tell()
                    row = json.loads(raw)
                    if row.get('run_id') == self.active_run:
                        frames.append(row)
        return frames, cursor

    def _payload(self, frames: list[dict]) -> dict:
        snapshots = []
        for snapshot in frames:
            coords = []
            for agent in snapshot['agents'][:MAX_VISIBLE_AGENTS]:
                pos = [agent['id'], agent['x'], agent['y']]
                if 'type' in agent:  # public visible A/B labels in Schelling, not its hidden rule
                    pos.append(agent['type'])
                coords.append(pos)
            snapshots.append({'t': snapshot['step'], 'p': coords})
        return {
            'round': self.round, 'observations': snapshots,
            'observation_range': {'first_step': frames[0]['step'], 'last_step': frames[-1]['step']},
            'visible_agents': len(snapshots[-1]['p']),
            'coverage': 'complete' if frames[-1]['total_agents'] <= MAX_VISIBLE_AGENTS else 'partial',
            'previous_hypotheses': list(self.rule_ledger.values()),
            'task': 'Update your hypotheses using only these observations. '
                    'Return continue when evidence is insufficient.',
        }

    def _abort_if_requested(self) -> None:
        if self.paths['stop-now.request'].exists():
            raise Interrupted('stop-now requested')

    def _close_http(self) -> None:
        with self._conn_lock:
            conn = self._connection
            if conn is not None:
                try:
                    if conn.sock:
                        conn.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                conn.close()

    def _watch_controls(self) -> None:
        while not self._terminate.is_set():
            if self.paths['stop-now.request'].exists():
                self._close_http()
            if self.paths['resume.request'].exists():
                self.paths['stop.request'].unlink(missing_ok=True)
                self.paths['stop-now.request'].unlink(missing_ok=True)
                self.paths['resume.request'].unlink(missing_ok=True)
                if self.paused:
                    self.paused = False
                    self._event('analysis_resumed')
                    self._wakeup.set()
            time.sleep(0.25)

    def _stream(self, phase: str, messages: list[dict], predict: int, step: int):
        """Ollama stream; returns (reasoning, content, response statistics)."""
        self._abort_if_requested()
        payload = {
            'model': MODEL_NAME, 'messages': messages, 'think': phase == 'REASONING',
            'stream': True, 'format': 'json', 'tools': [],
            'options': {'num_ctx': OLLAMA_CONTEXT, 'num_predict': predict, 'temperature': 0.2},
        }
        conn = http.client.HTTPConnection(OLLAMA_HOST, OLLAMA_PORT, timeout=OLLAMA_TIMEOUT)
        with self._conn_lock:
            self._connection = conn
        thinking = ThinkingLines(lambda text: self._text('thinking.log', text), self.round, step)
        reason_parts: list[str] = []
        content_parts: list[str] = []
        stats: dict = {}
        try:
            conn.request('POST', '/api/chat', body=encode(payload).encode('utf-8'),
                         headers={'Content-Type': 'application/json'})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f'Ollama HTTP {response.status}: {response.read(300)!r}')
            while True:
                self._abort_if_requested()
                raw = response.readline()
                if not raw:
                    break
                if not raw.strip():
                    continue
                part = json.loads(raw)
                if part.get('error'):
                    raise RuntimeError(str(part['error']))
                message = part.get('message') or {}
                rationale = message.get('thinking') or ''
                if rationale:
                    reason_parts.append(rationale)
                    thinking.add(rationale)
                    self._event('thinking_chunk', round=self.round, step=step, text=rationale)
                    self.reasoning_chars += len(rationale)
                response_text = message.get('content') or ''
                if response_text:
                    content_parts.append(response_text)
                    self._event('answer_chunk', round=self.round, step=step,
                                phase=phase, text=response_text)
                    self.json_chars += len(response_text)
                if part.get('done'):
                    stats = {key: part[key] for key in (
                        'done_reason', 'eval_count', 'prompt_eval_count', 'total_duration',
                        'eval_duration') if key in part}
                    self._event('generation_finished', phase=phase, round=self.round,
                                step=step, **stats)
                    break
                # Status is intentionally throttled to once per second.
                if not hasattr(self, '_last_status_at') or time.monotonic() - self._last_status_at > 1:
                    self._last_status_at = time.monotonic()
                    self._status()
            self._abort_if_requested()
        except (OSError, http.client.HTTPException) as exc:
            if self.paths['stop-now.request'].exists():
                raise Interrupted('Ollama generation interrupted by STOP-NOW') from exc
            raise
        finally:
            thinking.finish()
            with self._conn_lock:
                if self._connection is conn:
                    self._connection = None
            conn.close()
        return ''.join(reason_parts), ''.join(content_parts), stats

    def _infer(self, message: dict, last_step: int) -> tuple[dict, dict]:
        self.reasoning_chars = 0
        self.json_chars = 0
        pending = self.paths['reasoning_pending.json']
        context_key = encode({'run': self.active_run, 'round': self.round, 'payload': message})
        import hashlib
        fingerprint = hashlib.sha256(context_key.encode('utf-8')).hexdigest()
        data = None
        if pending.is_file():
            data = json.loads(pending.read_text(encoding='utf-8'))
            if data.get('fingerprint') != fingerprint:
                data = None
        if data is None:
            self._phase('REASONING', f'step={last_step}')
            reasoning, possible_answer, stats = self._stream('REASONING', [
                {'role': 'system', 'content': PROMPT},
                {'role': 'user', 'content': encode(message)},
            ], REASONING_TOKENS, last_step)
            data = {'fingerprint': fingerprint, 'reasoning': reasoning,
                    'possible_answer': possible_answer, 'reasoning_stats': stats,
                    'run_id': self.active_run, 'round': self.round, 'step': last_step}
            atomic_json(pending, data)
            self._event('reasoning_saved', round=self.round, step=last_step,
                        characters=len(reasoning), done_reason=stats.get('done_reason'))

        # A complete JSON from phase one is usable; otherwise consolidate in a second call.
        possible_answer = data.get('possible_answer') or ''
        if possible_answer and data.get('reasoning_stats', {}).get('done_reason') != 'length':
            try:
                answer = json.loads(possible_answer)
                if isinstance(answer, dict):
                    return self._validate(answer), {'reasoning': data.get('reasoning_stats', {})}
            except (ValueError, TypeError):
                pass
        summary_input = {
            'observations': message['observations'],
            'observation_range': message['observation_range'],
            'previous_hypotheses': message['previous_hypotheses'],
            'reasoning': data.get('reasoning', '')[-MAX_REASONING_CHARS:],
            'task': 'Consolidate the observed evidence and reasoning into the required '
                    'JSON object. Return only valid JSON; do not introduce unsupported claims.',
        }
        last_error = None
        for attempt in range(1, JSON_RETRIES + 1):
            self._phase('WRITING_JSON', f'step={last_step} attempt={attempt}')
            try:
                _, output, stats = self._stream('WRITING_JSON', [
                    {'role': 'system', 'content': PROMPT},
                    {'role': 'user', 'content': encode(summary_input)},
                ], JSON_TOKENS, last_step)
                answer = self._validate(json.loads(output))
                return answer, {'reasoning': data.get('reasoning_stats', {}), 'json': stats}
            except Interrupted:
                raise
            except (ValueError, TypeError, RuntimeError) as exc:
                last_error = exc
                self._event('consolidation_error', round=self.round, attempt=attempt,
                            message=str(exc))
        raise RuntimeError(f'JSON non valido dopo {JSON_RETRIES} tentativi: {last_error}')

    @staticmethod
    def _validate(answer: dict) -> dict:
        if not isinstance(answer, dict):
            raise ValueError('Expected JSON object')
        required = {'decision', 'global_confidence', 'rules', 'global_uncertainties'}
        if set(answer) != required:
            raise ValueError(f'Expected exactly {sorted(required)}, got {sorted(answer)}')
        if answer['decision'] not in ('continue', 'final'):
            raise ValueError('Invalid decision')
        def confidence(value):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError('Confidence must be numeric')
            value = float(value)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Confidence outside [0,1]')
            return value
        answer['global_confidence'] = confidence(answer['global_confidence'])
        if not isinstance(answer['global_uncertainties'], list) or not all(
            isinstance(v, str) for v in answer['global_uncertainties']
        ):
            raise ValueError('global_uncertainties must be string array')
        if not isinstance(answer['rules'], list):
            raise ValueError('rules must be an array')
        fields = {'rule_id', 'natural_language', 'mathematical_law',
                  'variables', 'evidence', 'uncertainties', 'confidence'}
        ids = set()
        for rule in answer['rules']:
            if not isinstance(rule, dict) or set(rule) != fields:
                raise ValueError('Invalid rule fields')
            if any(not isinstance(rule[k], str) or not rule[k].strip()
                   for k in ('rule_id', 'natural_language', 'mathematical_law')):
                raise ValueError('Invalid rule text')
            if rule['rule_id'] in ids:
                raise ValueError('Duplicate rule ID')
            ids.add(rule['rule_id'])
            if not isinstance(rule['variables'], dict) or not all(
                isinstance(k, str) and isinstance(v, str)
                for k, v in rule['variables'].items()
            ):
                raise ValueError('Invalid variables')
            for key in ('evidence', 'uncertainties'):
                if not isinstance(rule[key], list) or not all(
                    isinstance(v, str) for v in rule[key]
                ):
                    raise ValueError(f'Invalid {key}')
            rule['confidence'] = confidence(rule['confidence'])
        return answer

    def _update_ledger(self, answer: dict) -> None:
        """Keep old rules when the model omits them; never silently erase hypotheses."""
        previous = dict(self.rule_ledger)
        current = {r['rule_id']: r for r in answer['rules']}
        for rid, old in previous.items():
            if rid not in current:
                current[rid] = old
                self._text('monitor.log', f'[{timestamp()}] ROUND {self.round} {rid} RETAINED (not mentioned)')
        for rid, rule in current.items():
            old = previous.get(rid)
            if old is None:
                change = 'NEW'
            elif old == rule:
                change = 'UNCHANGED'
            elif old['mathematical_law'] != rule['mathematical_law']:
                change = 'EQUATION_REVISED'
            elif old['natural_language'] != rule['natural_language']:
                change = 'EXPLANATION_REVISED'
            else:
                change = 'UPDATED'
            self._jsonl('rule_history.jsonl', {
                'timestamp': timestamp(), 'round': self.round,
                'rule_id': rid, 'change': change, 'previous': old, 'current': rule,
            })
            self._text('monitor.log', f'[{timestamp()}] ROUND {self.round} RULE {rid} '
                       f'{change} confidence={rule["confidence"]:.3f}')
        self.rule_ledger = current
        answer['rules'] = list(current.values())
        self._text('monitor.log', f'[{timestamp()}] ROUND {self.round} '
                   f'global_confidence={answer["global_confidence"]:.3f} '
                   f'rules={len(current)} decision={answer["decision"]}')

    def _do_pause(self, interrupted: bool = False) -> None:
        self.paused = True
        self._checkpoint()
        self._event('analysis_paused', immediate=interrupted)
        self._phase('PAUSED', 'checkpoint salvato')
        while not self._terminate.is_set() and self.paused:
            self._wakeup.wait(0.5)
            self._wakeup.clear()
        if not self._terminate.is_set():
            self._phase('COLLECTING', 'ripresa')

    def _has_end(self) -> bool:
        return self.active_run in self.end_step_by_run or self.paths['finish.request'].exists() or self.offline

    def _finalize(self, reason: str) -> None:
        self.finished = True
        ans = self.last_answer or self.best_answer or {}
        output = {
            'timestamp': timestamp(), 'model': MODEL_NAME, 'mode': self.mode,
            'run_id': self.active_run, 'last_observed_step': self.last_processed_step,
            'completed_rounds': self.round - 1, 'stop_reason': reason,
            'status': 'conclusive' if ans.get('decision') == 'final' else 'inconclusive',
            'global_confidence': ans.get('global_confidence'),
            'rules': list(self.rule_ledger.values()),
            'global_uncertainties': ans.get('global_uncertainties', []),
            'best_answer': self.best_answer,
            'caveat': 'LLM confidence does not verify ground-truth correctness.',
        }
        atomic_json(self.paths['rules.json'], output)
        self._checkpoint()
        self._event('analysis_stopped', reason=reason, result=str(self.paths['rules.json']))
        self._phase('FINISHED')
        self._terminate.set()

    def _worker_loop(self) -> None:
        try:
            self._loop()
        except Exception as exc:
            self._event('worker_crashed', error=repr(exc))
            self._phase('ERROR', str(exc))
            self._checkpoint()
            self._terminate.set()
            raise

    def _loop(self) -> None:
        while not self._terminate.is_set():
            if self.paths['stop.request'].exists() or self.paths['stop-now.request'].exists():
                self._do_pause(interrupted=self.paths['stop-now.request'].exists())
                continue
            with self._state_lock:
                run = self.active_run
            if run is None:
                self._wakeup.wait(timeout=0.5)
                self._wakeup.clear()
                continue
            frames, end_offset = self._read_batch()
            n = len(frames)
            end_known = self._has_end()
            with self._state_lock:
                idle = time.monotonic() - self.last_capture_at
            # Continuous: 5-6 sequential frames; Block: 5 snapshots, unless end/idle.
            enough = n >= self.spec['minimum'] or (n > 0 and (end_known or idle >= IDLE_FLUSH_SECONDS))
            if not enough:
                if n == 0 and end_known:
                    self._finalize('offline_data_exhausted' if self.offline else 'simulation_finished')
                    return
                self._phase('COLLECTING')
                self._wakeup.wait(timeout=0.5)
                self._wakeup.clear()
                continue
            last_step = frames[-1]['step']
            first_step = frames[0]['step']
            message = self._payload(frames)
            self._event('analysis_started', round=self.round, first_step=first_step,
                        last_step=last_step, frames=n, run_id=run)
            try:
                answer, statistics = self._infer(message, last_step)
            except Interrupted:
                self._event('analysis_interrupted', round=self.round, step=last_step)
                self._do_pause(interrupted=True)
                continue  # do not advance file cursor
            except Exception as exc:
                self.total_errors += 1
                self._event('ollama_error', round=self.round, step=last_step,
                            total_errors=self.total_errors, message=str(exc))
                self._phase('ERROR', str(exc))
                self._checkpoint()
                # Do not discard the failed block; retry with same data.
                for _ in range(10):
                    if self.paths['stop.request'].exists() or self.paths['stop-now.request'].exists():
                        break
                    time.sleep(0.5)
                continue
            self._phase('VALIDATING', f'step={last_step}')
            if run != self.active_run:
                self._event('analysis_discarded_after_reset', run_id=run)
                continue
            # Reconcile all prior rules before committing the round.
            self._update_ledger(answer)
            # Persist JSON before checkpointing file cursor.
            self._jsonl('decisions.jsonl', {
                'timestamp': timestamp(), 'run_id': run, 'round': self.round,
                'first_step': first_step, 'last_step': last_step, 'response': answer,
                'ollama_stats': statistics,
            })
            self.cursor = end_offset
            self.last_processed_step = last_step
            self.processed_by_run[run] = self.processed_by_run.get(run, 0) + n
            self.last_answer = answer
            if answer['global_confidence'] > self.best_confidence:
                self.best_confidence = answer['global_confidence']
                self.best_answer = dict(answer)
            self.history.append({'round': self.round, 'rules': answer['rules'],
                                 'global_uncertainties': answer['global_uncertainties']})
            self.round += 1
            self.paths['reasoning_pending.json'].unlink(missing_ok=True)
            self._checkpoint()
            self._event('analysis_completed', round=self.round - 1, step=last_step,
                        confidence=answer['global_confidence'])
            self._phase('ROUND_COMPLETED', f'step={last_step}')
            # In continuous mode, never stop solely on self-declared confidence.
            # In block mode, likewise retain all evidence until user-set end.
        
    def join(self) -> None:
        self._worker.join()

    def close(self) -> None:
        """Stop observer threads and release the session lock; do not touch Mesa."""
        self._terminate.set()
        self._wakeup.set()
        self._close_http()
        if self._worker.is_alive():
            self._worker.join(timeout=3)
        if self._watcher.is_alive():
            self._watcher.join(timeout=3)
        self._worker_lock_file.close()


def install_listener(model_class: type, mode: str) -> Observer:
    """Patch the model's step method once; capture follows every Mesa step."""
    key = f'_observation_{mode}_installed'
    if getattr(model_class, '_observation_mode', None) not in (None, mode):
        raise RuntimeError('Attiva un solo listener per volta.')
    observer = getattr(model_class, f'_observer_{mode}', None)
    if observer is not None:
        return observer
    observer = Observer(mode)
    original_step = model_class.step

    def step_with_capture(model, *args, **kwargs):
        result = original_step(model, *args, **kwargs)
        try:
            observer.observe_after_step(model)
        except Exception as exc:
            observer._event('capture_error', message=str(exc))
        return result

    model_class.step = step_with_capture
    setattr(model_class, key, True)
    setattr(model_class, '_observation_mode', mode)
    setattr(model_class, f'_observer_{mode}', observer)
    return observer


def cli(mode: str) -> None:
    parser = argparse.ArgumentParser(description=f'Mesa {mode} observer')
    action = parser.add_mutually_exclusive_group(required=True)
    for command in ('stop', 'stop-now', 'resume', 'resume-offline', 'status', 'watch', 'finish'):
        action.add_argument('--' + command, action='store_true')
    parser.add_argument('--session', type=Path, help='Session directory; defaults to most recent')
    args = parser.parse_args()
    try:
        session = (args.session or latest_session(mode)).resolve()
        if args.resume_offline:
            observer = Observer(mode, session=session, offline=True)
            print(f'[{timestamp()}] RESUME OFFLINE: {session}', flush=True)
            try:
                observer.join()
            except KeyboardInterrupt:
                observer._checkpoint()
                observer._terminate.set()
                print('Checkpoint conservato. Ripeti --resume-offline.', flush=True)
            return
        if args.status or args.watch:
            while True:
                status_file = session / 'status.json'
                if status_file.exists():
                    print(json.dumps(json.loads(status_file.read_text(encoding='utf-8')),
                                     ensure_ascii=False, indent=2), flush=True)
                else:
                    print('Nessuno status.json disponibile.', flush=True)
                if not args.watch:
                    return
                time.sleep(3)
        command = 'stop-now' if args.stop_now else ('stop' if args.stop else
                  ('resume' if args.resume else 'finish'))
        if command == 'resume':
            (session / 'resume.request').touch()
        else:
            (session / f'{command}.request').touch()
        print(f'[{timestamp()}] {command.upper()} richiesto: {session}', flush=True)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.exit(1, f'Errore: {exc}\n')
