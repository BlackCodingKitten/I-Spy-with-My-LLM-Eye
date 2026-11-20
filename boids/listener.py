"""External, observation-only Boids Silent Listener using offline vLLM.

One concise rule *update* is requested per step. Python maintains the complete
hypothesis register and an observation-derived evidence ledger separately.
No model source, hidden weights, or private ground truth are provided to the LLM.
"""
from __future__ import annotations

import json
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class Rule(BaseModel):
    model_config = ConfigDict(extra='forbid')
    rule_id: str = Field(min_length=1, max_length=16, description='A stable ID, e.g. h1')
    natural_language: str = Field(min_length=1, max_length=120, description='One short, falsifiable hypothesis')
    mathematical_law: str = Field(min_length=1, max_length=100, description='Short relation or unknown')
    confidence: float = Field(ge=0.0, le=1.0)
    status: Literal['tentative', 'supported', 'rejected']
    evidence: str = Field(min_length=1, max_length=100, description='Specific observed change')
    proposed_test: str = Field(min_length=1, max_length=110, description='One falsification test')


class Hypotheses(BaseModel):
    """Complete accumulated register persisted after every step."""
    model_config = ConfigDict(extra='forbid')
    decision: Literal['continue', 'final']
    global_confidence: float = Field(ge=0.0, le=1.0)
    rules: list[Rule]

    @model_validator(mode='after')
    def unique_ids(self):
        ids = [r.rule_id for r in self.rules]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate rule IDs')
        return self


class RuleUpdate(BaseModel):
    """Small response schema, with the same three top-level fields.

    `rules` contains zero or ONE new/revised rule. The controller merges it
    into the full register, preserving other hypotheses between rounds.
    """
    model_config = ConfigDict(extra='forbid')
    decision: Literal['continue']
    global_confidence: float = Field(ge=0.0, le=1.0)
    rules: list[Rule] = Field(max_length=1)


SYSTEM_PROMPT = '''Infer unknown agent behavior from COMPLETE observations of a 2D simulation.
Use changes between steps AND cumulative observational evidence to propose ONE short, tentative, falsifiable relation.
Cumulative evidence is descriptive, not causal proof. Base hypotheses only on observed data, not assumed hidden rules or coefficients.
If a transition is shown, actively look for a testable conjecture; low confidence is fine.
Use rules=[] only if no defensible conjecture is possible. Do not invent evidence.
One new rule id (h1, h2...) or a revision of an existing id; Python preserves the rest.
No statistical verification yet: decision must be continue. Output JSON only.'''


class GenerationValidationError(ValueError):
    """Invalid output from the constrained-generation step."""


def parse_response(raw_text: str, finish_reason: str | None,
                   output_token_count: int, max_output_tokens: int,
                   *, step: int | None = None) -> RuleUpdate:
    if finish_reason == 'length':
        raise GenerationValidationError(
            f'Output token limit reached ({output_token_count}/{max_output_tokens}); JSON may be truncated'
        )
    try:
        update = RuleUpdate.model_validate_json(raw_text)
    except ValidationError as exc:
        raise GenerationValidationError(
            f'Invalid JSON/schema (finish_reason={finish_reason!r}, '
            f'{output_token_count}/{max_output_tokens} tokens): {exc.errors(include_url=False)[:2]}'
        ) from exc
    if step == 0 and update.rules:
        # A tentative hypothesis from one snapshot is not automatically false,
        # but it must not be presented as causally established.
        pass
    return update


def merge_register(previous: Hypotheses | None, update: RuleUpdate) -> Hypotheses:
    """Stable persistent memory; no silent deletion or reset between rounds."""
    existing = list(previous.rules) if previous is not None else []
    positions = {rule.rule_id: idx for idx, rule in enumerate(existing)}
    for rule in update.rules:
        if rule.rule_id in positions:
            existing[positions[rule.rule_id]] = rule
        else:
            existing.append(rule)
            positions[rule.rule_id] = len(existing) - 1
    # Preserve EXACTLY what the model reported, including scientifically
    # inconsistent confidence. Diagnostics are tracked separately. Never silently
    # replace this figure with zero or the previous step's confidence.
    return Hypotheses(decision='continue',
                      global_confidence=update.global_confidence, rules=existing)


def confidence_diagnostics(result: Hypotheses, update: RuleUpdate) -> dict:
    """Audit semantic consistency without rewriting the original model output.

    Confidence is MODEL-REPORTED, not a calibrated statistical probability.
    An empty cumulative rule register cannot justify positive confidence in
    inferred rules. A nonempty register can legitimately have no new updates.
    """
    if not result.rules and update.global_confidence > 0.0:
        return {
            'status': 'inconsistent_empty_register',
            'reported_global_confidence': update.global_confidence,
            'rule_count': 0,
            'message': 'Positive confidence reported despite zero accumulated hypotheses',
        }
    return {
        'status': 'ok',
        'reported_global_confidence': update.global_confidence,
        'rule_count': len(result.rules),
    }


def count_template_tokens(rendered: Any) -> int:
    if hasattr(rendered, 'input_ids'):
        ids = rendered.input_ids
    elif isinstance(rendered, dict):
        ids = rendered['input_ids']
    else:
        ids = rendered
    if hasattr(ids, 'tolist'):
        ids = ids.tolist()
    if not isinstance(ids, (list, tuple)):
        raise TypeError(f'Unexpected token IDs type: {type(ids).__name__}')
    if ids and isinstance(ids[0], (list, tuple)):
        if len(ids) != 1:
            raise ValueError('Expected one prompt, got a batch')
        ids = ids[0]
    return len(ids)


def observed_changes(previous: dict | None, current: dict) -> dict:
    """Transitions for ALL agents. Uses toroidal shortest displacement."""
    columns = ['id', 'previous_position', 'delta_position',
               'previous_direction', 'delta_direction',
               'previous_color', 'previous_neighbor_ids']
    if previous is None:
        return {'previous_step': None, 'columns': columns, 'rows': []}
    prev_by_id = {a['id']: a for a in previous['agents']}
    width, height = current['world']['width'], current['world']['height']
    rows = []
    for a in current['agents']:
        old = prev_by_id[a['id']]
        raw_dx = a['position'][0] - old['position'][0]
        raw_dy = a['position'][1] - old['position'][1]
        dx = (raw_dx + width / 2) % width - width / 2
        dy = (raw_dy + height / 2) % height - height / 2
        rows.append([
            a['id'], old['position'], [round(dx, 4), round(dy, 4)],
            old['direction'],
            [round(a['direction'][j] - old['direction'][j], 4) for j in range(2)],
            old['color'], [n['id'] for n in old['neighbors']],
        ])
    return {'previous_step': previous['step'], 'columns': columns, 'rows': rows}


def format_register(previous: Hypotheses | None) -> str:
    if previous is None or not previous.rules:
        return '[]'
    # Preserve the full register on disk; send the model sufficient information
    # to update a hypothesis while minimizing redundant prompt text.
    return json.dumps([
        {'rule_id': r.rule_id, 'hypothesis': r.natural_language,
         'math': r.mathematical_law, 'status': r.status,
         'confidence': r.confidence, 'evidence': r.evidence,
         'proposed_test': r.proposed_test}
        for r in previous.rules
    ], separators=(',', ':'), ensure_ascii=False)




def compact_snapshot(snapshot: dict) -> dict:
    """Losslessly encode ALL observable agent fields as columnar rows.

    Raw snapshots on disk are NEVER compressed/modified. For LLM transport,
    keys common to every agent and neighbor appear exactly once. Raise if
    an unanticipated schema would lead to information loss.
    """
    expected_keys = {'step', 'world', 'agent_count', 'system_metrics', 'agents'}
    if set(snapshot) != expected_keys:
        raise ValueError('Unexpected snapshot fields: refusing lossy encoding')
    agents = snapshot['agents']
    agent_columns = list(agents[0]) if agents else []
    neighbors = [n for agent in agents for n in agent['neighbors']]
    neighbor_columns = list(neighbors[0]) if neighbors else ['id', 'distance', 'relative_position']
    if any(set(a) != set(agent_columns) for a in agents):
        raise ValueError('Inconsistent agent fields: refusing lossy encoding')
    if any(set(n) != set(neighbor_columns) for n in neighbors):
        raise ValueError('Inconsistent neighbor fields: refusing lossy encoding')
    agent_rows = []
    for agent in agents:
        row = []
        for key in agent_columns:
            if key == 'neighbors':
                row.append([[n[k] for k in neighbor_columns] for n in agent['neighbors']])
            else:
                row.append(agent[key])
        agent_rows.append(row)
    return {
        'step': snapshot['step'],
        'world': snapshot['world'],
        'agent_count': snapshot['agent_count'],
        'system_metrics': snapshot['system_metrics'],
        'agent_columns': agent_columns,
        'neighbor_columns': neighbor_columns,
        'agents': agent_rows,
    }


def expand_snapshot(compact: dict) -> dict:
    """Inverse of compact_snapshot, used to test data fidelity."""
    agents = []
    for row in compact['agents']:
        agent = dict(zip(compact['agent_columns'], row, strict=True))
        agent['neighbors'] = [
            dict(zip(compact['neighbor_columns'], values, strict=True))
            for values in agent['neighbors']
        ]
        agents.append(agent)
    return {
        'step': compact['step'], 'world': compact['world'],
        'agent_count': compact['agent_count'],
        'system_metrics': compact['system_metrics'], 'agents': agents,
    }


def compact_register(previous: Hypotheses | None) -> dict | list:
    """Retain every field of every past rule with one shared column schema."""
    if previous is None or not previous.rules:
        return []
    columns = list(Rule.model_fields)
    return {
        'columns': columns,
        'rows': [[getattr(rule, key) for key in columns] for rule in previous.rules]
        if previous else [],
    }


def make_observation_message(snapshot: dict, previous: Hypotheses | None,
                             previous_snapshot: dict | None,
                             *, compact: bool, evidence: dict | None = None) -> str:
    """One full observation: no sampling, truncation or fabricated facts."""
    dump = lambda value: json.dumps(value, separators=(',', ':'), ensure_ascii=False)
    reg = dump(compact_register(previous)) if compact else format_register(previous)
    state = dump(compact_snapshot(snapshot)) if compact else dump(snapshot)
    changes = dump(observed_changes(previous_snapshot, snapshot))
    # The evidence block is IDENTICAL in compact and verbose modes, making
    # the token baseline a comparison only of snapshot/register encoding.
    evidence_section = (
        f'Cumulative observational evidence (descriptive, not proof): {dump(evidence)}\n'
        if evidence is not None else ''
    )
    return (
        f'Step {snapshot["step"]}. Existing hypotheses: {reg}\n'
        f'Current complete snapshot: {state}\n'
        f'Changes since prior step: {changes}\n'
        + evidence_section +
        'Find one testable candidate relation (or none if no defensible evidence).'
    )


class SilentListener:
    def __init__(self, model_name: str, max_model_len: int = 4096,
                 max_output_tokens: int = 512, gpu_memory_utilization: float = 0.78,
                 seed: int = 42, thinking: bool = False, reasoning_tokens: int = 256,
                 prompt_format: Literal['compact', 'verbose'] = 'compact'):
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        self.max_model_len = max_model_len
        self.max_output_tokens = max_output_tokens
        self.thinking = thinking
        self.reasoning_tokens = reasoning_tokens
        self.prompt_format = prompt_format
        self.last_raw_text: str | None = None
        self.last_usage: dict | None = None
        self.last_attempts: list[dict] = []
        self.last_reasoning: dict | None = None
        self.last_confidence_validation: dict | None = None
        self.engine = LLM(
            model=model_name, dtype='float16', max_model_len=max_model_len,
            max_num_seqs=1, enforce_eager=True,
            gpu_memory_utilization=gpu_memory_utilization,
            language_model_only=True, trust_remote_code=False, seed=seed,
        )
        # Avoid purely greedy decoding and unbounded text. The final answer is
        # generated WITHOUT thinking and WITH structured JSON constraints.
        self.sampling = SamplingParams(
            temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.0,
            max_tokens=max_output_tokens,
            structured_outputs=StructuredOutputsParams(json=RuleUpdate.model_json_schema()),
        )
        self.reasoning_sampling = SamplingParams(
            temperature=1.0, top_p=0.95, top_k=20,
            repetition_penalty=1.0, max_tokens=reasoning_tokens,
        )

    def _check_prompt_size(self, messages: list[dict], *, thinking: bool,
                           reserved_output: int) -> int:
        tokenizer = self.engine.get_tokenizer()
        encoded = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=thinking, return_dict=False,
        )
        preflight = count_template_tokens(encoded)
        if preflight + reserved_output > self.max_model_len:
            raise ValueError(
                f'Complete snapshot does not fit: {preflight} prompt + '
                f'{reserved_output} output > {self.max_model_len} context. '
                'No agents or fields were truncated.'
            )
        return preflight

    def _check_prompt_size_unbounded(self, messages: list[dict], *, thinking: bool) -> int:
        encoded = self.engine.get_tokenizer().apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=thinking, return_dict=False,
        )
        return count_template_tokens(encoded)

    def _run_reasoning(self, base_message: str) -> str:
        """Separate bounded thinking call; final JSON is a different call.

        Some 0.8B checkpoints generate endless thinking. If the reasoning pass
        reaches the budget without final text, log it and proceed without notes.
        """
        messages = [
            {'role': 'system', 'content': 'Analyze observational evidence cautiously. Do not invent hidden rules.'},
            {'role': 'user', 'content': base_message +
             '\nBriefly identify at most one possible relationship to test. No JSON needed.'},
        ]
        preflight = self._check_prompt_size(messages, thinking=True,
                                           reserved_output=self.reasoning_tokens)
        started = time.perf_counter()
        output = self.engine.chat(
            messages, sampling_params=self.reasoning_sampling,
            chat_template_kwargs={'enable_thinking': True}, use_tqdm=False,
        )[0]
        gen = output.outputs[0]
        raw = gen.text
        self.last_reasoning = {
            'raw': raw,
            'usage': {
                'input_tokens': len(output.prompt_token_ids) if output.prompt_token_ids is not None else preflight,
                'output_tokens': len(gen.token_ids),
                'finish_reason': gen.finish_reason,
                'latency_seconds': round(time.perf_counter() - started, 3),
            },
        }
        # Explicit end of Qwen thinking marks finalized text. Avoid feeding
        # truncated internal thinking or excessive repetition into the JSON pass.
        if '</think>' in raw:
            return raw.rsplit('</think>', 1)[-1].strip()[:280]
        if '<think>' in raw or gen.finish_reason == 'length':
            return ''
        return raw.strip()[:280]

    def observe(self, snapshot: dict, previous: Hypotheses | None,
                previous_snapshot: dict | None = None,
                evidence: dict | None = None):
        self.last_raw_text = None
        self.last_usage = None
        self.last_attempts = []
        self.last_reasoning = None
        self.last_confidence_validation = None
        step = snapshot['step']
        base_message = make_observation_message(
            snapshot, previous, previous_snapshot,
            compact=(self.prompt_format == 'compact'), evidence=evidence,
        )
        # Exact baseline is computed with the SAME model tokenizer later.
        verbose_message = make_observation_message(
            snapshot, previous, previous_snapshot,
            compact=False, evidence=evidence,
        )
        without_evidence_message = make_observation_message(
            snapshot, previous, previous_snapshot,
            compact=(self.prompt_format == 'compact'), evidence=None,
        )
        notes = self._run_reasoning(base_message) if self.thinking else ''
        retry_note = ''
        for attempt in range(2):
            messages = [
                {'role': 'system', 'content': SYSTEM_PROMPT},
                {'role': 'user', 'content': base_message +
                 (f'\nPreliminary analysis: {notes}' if notes else '') + retry_note},
            ]
            preflight_tokens = self._check_prompt_size(
                messages, thinking=False, reserved_output=self.max_output_tokens)
            baseline_messages = [
                {'role': 'system', 'content': SYSTEM_PROMPT},
                {'role': 'user', 'content': verbose_message +
                 (f'\nPreliminary analysis: {notes}' if notes else '') + retry_note},
            ]
            baseline_tokens = self._check_prompt_size_unbounded(
                baseline_messages, thinking=False,
            )
            no_evidence_tokens = self._check_prompt_size_unbounded(
                [
                    {'role': 'system', 'content': SYSTEM_PROMPT},
                    {'role': 'user', 'content': without_evidence_message +
                     (f'\nPreliminary analysis: {notes}' if notes else '') + retry_note},
                ], thinking=False,
            )
            started = time.perf_counter()
            output = self.engine.chat(
                messages, sampling_params=self.sampling,
                chat_template_kwargs={'enable_thinking': False}, use_tqdm=False,
            )[0]
            elapsed = time.perf_counter() - started
            gen = output.outputs[0]
            raw = gen.text
            usage = {
                'input_tokens': len(output.prompt_token_ids) if output.prompt_token_ids is not None else preflight_tokens,
                'output_tokens': len(gen.token_ids),
                'latency_seconds': round(elapsed, 3),
                'finish_reason': gen.finish_reason,
                'attempt': attempt + 1,
                'verbose_baseline_tokens': baseline_tokens,
                'saved_input_tokens': baseline_tokens -
                                      (len(output.prompt_token_ids) if output.prompt_token_ids is not None
                                       else preflight_tokens),
                'prompt_format': self.prompt_format,
                'no_evidence_baseline_tokens': no_evidence_tokens,
                'evidence_overhead_tokens': preflight_tokens - no_evidence_tokens,
            }
            self.last_raw_text = raw
            self.last_usage = usage
            record = {'attempt': attempt + 1, 'raw': raw, 'usage': usage}
            self.last_attempts.append(record)
            try:
                update = parse_response(raw, gen.finish_reason,
                                        len(gen.token_ids), self.max_output_tokens,
                                        step=step)
                current = merge_register(previous, update)
                validation = confidence_diagnostics(current, update)
                self.last_confidence_validation = validation
                record['parsed_update'] = update.model_dump()
                record['confidence_validation'] = validation
                usage['reported_global_confidence'] = update.global_confidence
                usage['confidence_quality'] = validation['status']
                return current, raw, usage
            except GenerationValidationError as err:
                record['validation_error'] = str(err)
                # Doubling the same insufficient output budget wastes inference.
                if gen.finish_reason == 'length':
                    raise GenerationValidationError(
                        f'Output exceeded {self.max_output_tokens} tokens at step {step}; '
                        'not retrying unchanged budget. See raw_generations.jsonl.'
                    ) from err
                if attempt == 1:
                    raise GenerationValidationError(
                        f'Two invalid JSON attempts at step {step}. Last error: {err}. '
                        'See raw_generations.jsonl.'
                    ) from err
                retry_note = (
                    '\nPrevious output was invalid: ' + str(err) +
                    '\nCRITICAL: Output a single concise rule update (or an empty array). '
                    'Each description must be short; JSON only.'
                )
        raise AssertionError('Unreachable')
