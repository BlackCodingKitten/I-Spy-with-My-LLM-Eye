"""External, observation-only Boids Silent Listener using offline vLLM.

One concise rule *update* is requested per step. Python maintains the complete
hypothesis register and an observation-derived evidence ledger separately.
No model source, hidden weights, or private ground truth are provided to the LLM.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class Rule(BaseModel):
    """One model-reported, UNVERIFIED, falsifiable hypothesis."""
    model_config = ConfigDict(extra='forbid')
    id: str = Field(min_length=1, max_length=16, pattern=r'^h[1-9][0-9]*$')
    statement: str = Field(min_length=1, max_length=600)
    falsified_if: str = Field(min_length=1, max_length=600)
    evidence: str = Field(min_length=1, max_length=600)
    confidence: Literal['low', 'medium', 'high']

    @model_validator(mode='after')
    def validate_statement(self):
        if not self.statement.startswith('When ') or 'the agent tends to ' not in self.statement:
            raise ValueError('Statement must use: When ..., the agent tends to ...')
        if not self.statement.rstrip().endswith(('.', '!', '?')):
            raise ValueError('Hypothesis must be a complete sentence')
        if not self.falsified_if.strip().endswith(('.', '!', '?')):
            raise ValueError('Falsification criterion must be a complete sentence')
        for name in ('statement', 'falsified_if', 'evidence'):
            if re.search(r'\b(?:a|an|the|to|of|from|with|if|and|or|as|at|is|for|by|in|on)\s*$',
                         getattr(self, name).strip(), flags=re.IGNORECASE):
                raise ValueError(f'{name} ends with an incomplete expression')
        # A constrained decoder may close a string at the schema limit even if
        # its sentence is unfinished. Never silently persist this as a result.
        if len(self.evidence) == 600 and not self.evidence.rstrip().endswith(('.', '!', '?', ']', ')')):
            raise ValueError('Evidence at the 600-character ceiling appears truncated')
        return self


class Hypotheses(BaseModel):
    """Complete persistent hypothesis register, not statistical verification."""
    model_config = ConfigDict(extra='forbid')
    rules: list[Rule]
    decision: Literal['continue']
    reason_if_empty: str | None = Field(default=None, min_length=1, max_length=600)

    @model_validator(mode='after')
    def validate_register(self):
        ids = [r.id for r in self.rules]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate hypothesis IDs')
        if self.rules and self.reason_if_empty is not None:
            raise ValueError('reason_if_empty is only valid for an empty register')
        return self


class RuleUpdate(BaseModel):
    """Exactly one proposed/revised rule, except the strict empty-case."""
    model_config = ConfigDict(extra='forbid')
    rules: list[Rule] = Field(min_length=0, max_length=1)
    decision: Literal['continue']
    reason_if_empty: str | None = Field(default=None, min_length=1, max_length=600)

    @model_validator(mode='after')
    def validate_update(self):
        if self.rules and self.reason_if_empty is not None:
            raise ValueError('Do not provide reason_if_empty when a rule is supplied')
        if not self.rules and not self.reason_if_empty:
            raise ValueError('Empty rules requires a specific reason_if_empty')
        return self


SYSTEM_PROMPT = """You are the hypothesis generation stage of a pipeline that infers the hidden behavior of an agent in a 2D multi-agent simulation. You receive COMPLETE observations: step-by-step transitions and cumulative descriptive evidence. A later stage will test your hypothesis statistically. You do not verify anything yourself.

YOUR TASK
Propose exactly ONE tentative rule that describes how the agent behaves. The rule can be new (a new id such as h1, h2, ...) or a revision of an existing id. Producing a rule is the DEFAULT outcome. Returning an empty rules list is a failure of the task in almost every case.

WHY A RULE IS EXPECTED
This is a hypothesis generation stage, not a verification stage. A hypothesis does not need to be correct, complete or proven. It must be specific, consistent with at least part of the observed data, and falsifiable by later statistical tests. A wrong but testable rule is more useful than no rule, because the next stage can reject it. An empty answer gives the next stage nothing to test.

MANDATORY PROCEDURE (follow it in order)
1. Read the transitions. For the agent, list what changed between consecutive steps (position, heading, speed, distance to other entities, distance to walls or boundaries, neighbors, and any other observed variable).
2. Read the cumulative evidence. Look for regularities, correlations, threshold-like patterns or recurring co-occurrences between a situation and a subsequent change.
3. Check the existing rules, if any are provided. Do not duplicate them. If the evidence refines or contradicts one of them, revise that id. If it points to a different aspect of behavior, create a new id.
4. Among the candidate regularities, pick the one that is most discriminative. Prefer a rule that would be false in many plausible alternative scenarios over a rule that is true almost by construction. Avoid vacuous statements such as "the agent moves" or "the agent changes position".
5. Rewrite it as a conditional statement of the form "When <observable condition>, the agent tends to <observable action or change>".
6. Verify that both the condition and the action use only quantities that appear in the observations. Do not introduce hidden variables, unobserved coefficients, internal goals or mechanisms you cannot see. Use numeric thresholds only if the data supports them, otherwise use qualitative comparisons such as "closer than before" or "above its typical value".
7. State which observation would contradict the rule.
8. Assign a confidence level. Low confidence is explicitly allowed and encouraged when evidence is thin.

WHEN A TRANSITION IS SHOWN
If at least one transition is provided, a defensible conjecture ALWAYS exists. Even a single transition supports a tentative rule such as a tendency to move toward or away from something, to keep or change direction, to speed up or slow down, or to react to proximity. Choose one and state it with low confidence if needed.

WHEN rules=[] IS ALLOWED
Use an empty rules list ONLY if ALL of the following are true:
- no transition is available, or all available states are identical and unchanged
- nothing in the cumulative evidence varies
- you can state in one sentence the exact reason why no testable statement can be formed
Doubt, uncertainty, low confidence, weak evidence or lack of statistical proof are NOT valid reasons to return an empty list. If you are hesitating, output a low-confidence rule instead.

STRICT CONSTRAINTS
- Cumulative evidence is descriptive, not causal proof. Treat it as a source of patterns to test, not as confirmation.
- Do not invent evidence, numbers or events that are not in the input.
- Propose only ONE rule per answer. Python preserves all other rules, so do not repeat them.
- No statistical verification has been done yet, so the top-level "decision" must always be "continue".
- The statement must be a single sentence, concrete, short and testable.

FINAL SELF-CHECK (do this silently before answering)
- Is there exactly one rule in the list?
- Does the statement follow the "When ..., the agent tends to ..." form?
- Does every quantity in the statement appear in the input?
- Is "falsified_if" a concrete observation and not a restatement of the rule?
- Is "decision" equal to "continue"?
- Is the output pure JSON with nothing before or after it?

OUTPUT FORMAT
Output valid JSON only, with no text before or after it, no markdown fences and no comments.

Schema:
{
  "rules": [
    {
      "id": "h1",
      "statement": "When <observable condition>, the agent tends to <observable action or change>.",
      "falsified_if": "<concrete observation that would contradict the rule>",
      "evidence": "<specific steps or patterns in the input that suggested the rule>",
      "confidence": "low" | "medium" | "high"
    }
  ],
  "decision": "continue"
}

Only if the conditions for an empty list are all met, output:
{
  "rules": [],
  "reason_if_empty": "<one sentence>",
  "decision": "continue"
}

FORMAT EXAMPLE (the content is only an illustration of the format, never copy it)
{"rules": [{"id": "h1", "statement": "When the distance to the nearest other agent decreases between two steps, the agent tends to increase its speed in the following step.", "falsified_if": "Across the observed steps, speed does not increase more often after a decrease in nearest-neighbor distance than after an increase.", "evidence": "Speed rises after the closing-distance transitions shown in the first and third steps.", "confidence": "low"}], "decision": "continue"}
"""


class GenerationValidationError(ValueError):
    """Invalid output from the constrained-generation step."""


def _has_observable_variation(snapshot: dict, previous_snapshot: dict | None,
                              evidence: dict | None) -> bool:
    """Detect whether the no-rule exception could apply without hidden state.

    At step zero, cross-sectional variation can support tentative statements.
    At later steps, any changed agent variable supports a transition hypothesis.
    This is a conservative procedural check, not a claim of scientific proof.
    """
    agents = snapshot.get('agents', [])
    if previous_snapshot is not None:
        prev = {a['id']: a for a in previous_snapshot.get('agents', [])}
        for a in agents:
            if a['id'] not in prev or a != prev[a['id']]:
                return True
    for key in ('position', 'direction', 'velocity', 'speed', 'heading_degrees',
                'color', 'neighbor_count', 'neighbors'):
        if len({json.dumps(a.get(key), sort_keys=True) for a in agents}) > 1:
            return True
    if evidence:
        for name in ('observed_neighbor_count_color_rows',
                     'previous_neighbor_count_turn_rows'):
            if len(evidence.get(name, [])) > 1:
                return True
        for name in ('last_transition',):
            item = evidence.get(name)
            if item and any(item.get(k, 0) for k in
                            ('mean_abs_turn_degrees', 'mean_displacement',
                             'mean_abs_neighbor_count_change', 'color_changes')):
                return True
    return False


def parse_response(raw_text: str, finish_reason: str | None,
                   output_token_count: int, max_output_tokens: int,
                   *, step: int | None = None, snapshot: dict | None = None,
                   previous_snapshot: dict | None = None,
                   evidence: dict | None = None) -> RuleUpdate:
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
    if not update.rules and snapshot is not None and _has_observable_variation(
            snapshot, previous_snapshot, evidence):
        raise GenerationValidationError(
            'Empty rules are not permitted: observable variation or transitions exist. '
            'Propose one low-confidence falsifiable conjecture instead.'
        )
    return update


def merge_register(previous: Hypotheses | None, update: RuleUpdate) -> Hypotheses:
    """Keep all prior rules and apply at most one new/revised proposal."""
    existing = list(previous.rules) if previous is not None else []
    positions = {rule.id: idx for idx, rule in enumerate(existing)}
    for rule in update.rules:
        if rule.id in positions:
            existing[positions[rule.id]] = rule
        else:
            existing.append(rule)
            positions[rule.id] = len(existing) - 1
    return Hypotheses(
        decision='continue', rules=existing,
        reason_if_empty=update.reason_if_empty if not existing else None,
    )


def generation_diagnostics(result: Hypotheses, update: RuleUpdate) -> dict:
    """No model-provided confidence is treated as statistical verification."""
    return {
        'status': 'hypothesis_proposed' if update.rules else 'empty_with_reason',
        'reported_rule_count': len(update.rules),
        'registered_rule_count': len(result.rules),
        'model_confidence': update.rules[0].confidence if update.rules else None,
        'statistical_verification': 'not_performed',
        'reason_if_empty': update.reason_if_empty,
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
    return json.dumps([r.model_dump() for r in previous.rules],
                      separators=(',', ':'), ensure_ascii=False)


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
        'Generate exactly one tentative rule; an empty list is allowed only under the system prompt exception.'
    )


class SilentListener:
    def __init__(self, model_name: str, max_model_len: int = 4096,
                 max_output_tokens: int = 512, gpu_memory_utilization: float = 0.78,
                 seed: int = 42, thinking: bool = False, reasoning_tokens: int = 256,
                 prompt_format: Literal['compact', 'verbose'] = 'compact',
                 max_retry_output_tokens: int = 1024):
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        self.max_model_len = max_model_len
        self.max_output_tokens = max_output_tokens
        if max_retry_output_tokens < max_output_tokens:
            raise ValueError('Retry output budget cannot be smaller than the first budget')
        self.max_retry_output_tokens = max_retry_output_tokens
        self.thinking = thinking
        self.reasoning_tokens = reasoning_tokens
        self.prompt_format = prompt_format
        self.last_raw_text: str | None = None
        self.last_usage: dict | None = None
        self.last_attempts: list[dict] = []
        self.last_reasoning: dict | None = None
        self.last_generation_validation: dict | None = None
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
        # The higher budget is used ONLY if the first JSON was cut off by the
        # output limit; never waste tokens on every successful response.
        self.retry_sampling = SamplingParams(
            temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.0,
            max_tokens=max_retry_output_tokens,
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
        self.last_generation_validation = None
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
        self._retry_due_to_length = False
        for attempt in range(2):
            # No larger budget is needed unless the previous answer was truncated.
            # Legacy mock engines without retry_sampling retain old test behavior.
            output_budget = (getattr(self, 'max_retry_output_tokens', self.max_output_tokens)
                             if attempt and self._retry_due_to_length else self.max_output_tokens)
            sampling = (self.retry_sampling if attempt and self._retry_due_to_length
                        else self.sampling)
            messages = [
                {'role': 'system', 'content': SYSTEM_PROMPT},
                {'role': 'user', 'content': base_message +
                 (f'\nPreliminary analysis: {notes}' if notes else '') + retry_note},
            ]
            preflight_tokens = self._check_prompt_size(
                messages, thinking=False, reserved_output=output_budget)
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
                messages, sampling_params=sampling,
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
                'output_budget_tokens': output_budget,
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
                                        len(gen.token_ids), output_budget,
                                        step=step, snapshot=snapshot,
                                        previous_snapshot=previous_snapshot,
                                        evidence=evidence)
                current = merge_register(previous, update)
                validation = generation_diagnostics(current, update)
                self.last_generation_validation = validation
                record['parsed_update'] = update.model_dump(exclude_none=True)
                record['generation_validation'] = validation
                usage['generation_quality'] = validation['status']
                usage['model_confidence'] = validation['model_confidence']
                return current, raw, usage
            except GenerationValidationError as err:
                record['validation_error'] = str(err)
                if gen.finish_reason == 'length':
                    # Retry with a bigger capped budget. The prompt context
                    # preflight above will refuse the retry if it cannot fit;
                    # no observations are truncated. Do not feed back the
                    # incomplete answer as if it were evidence.
                    bigger = getattr(self, 'max_retry_output_tokens', self.max_output_tokens)
                    if attempt == 0 and bigger > output_budget and hasattr(self, 'retry_sampling'):
                        self._retry_due_to_length = True
                        retry_note = ('\nThe preceding JSON was truncated. Return ONE very short '
                                      'tentative rule with a full falsification criterion; JSON only.')
                        continue
                    raise GenerationValidationError(
                        f'Output exceeded {output_budget} tokens at step {step}; '
                        'no further retry budget is configured. See raw_generations.jsonl.'
                    ) from err
                if attempt == 1:
                    raise GenerationValidationError(
                        f'Two invalid JSON attempts at step {step}. Last error: {err}. '
                        'See raw_generations.jsonl.'
                    ) from err
                retry_note = (
                    '\nPrevious output was invalid: ' + str(err) +
                    '\nCRITICAL: Generate exactly ONE complete, falsifiable, tentative rule. '
                    'Use confidence low if uncertain. Each text field must be at most 600 characters; JSON only.'
                )
        raise AssertionError('Unreachable')
