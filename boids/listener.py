"""External Silent Listener for complete Boids observations, using offline vLLM.

No rules, parameters or source code from the simulator enter the model prompt.
"""
from __future__ import annotations

import json
import time
from typing import Literal, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class Rule(BaseModel):
    model_config = ConfigDict(extra='forbid')
    rule_id: str = Field(description='Short stable ID, preserved when revising a hypothesis')
    natural_language: str = Field(description='One concise falsifiable hypothesis')
    mathematical_law: str = Field(description='Short plausible mathematical relation, or "unknown"')
    confidence: float = Field(ge=0.0, le=1.0)
    status: Literal['tentative', 'supported', 'rejected']
    evidence: str = Field(description='Specific reference to observed agent data or differences')
    proposed_test: str = Field(description='A concrete falsifiable test involving future observations')


class Hypotheses(BaseModel):
    model_config = ConfigDict(extra='forbid')
    decision: Literal['continue', 'final']
    global_confidence: float = Field(ge=0.0, le=1.0)
    rules: list[Rule] = Field(max_length=3)

    @model_validator(mode='after')
    def unique_ids(self):
        ids = [r.rule_id for r in self.rules]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate rule IDs')
        return self


SYSTEM_PROMPT = '''You are a scientific observer of a 2D multi-agent simulation.
You receive ALL agent data from the current step, plus changes since the preceding step.
The rules and source code are hidden from you. Infer falsifiable relationships
between observed states and subsequent changes. Never pretend to know a hidden
parameter. Do not take high confidence from a single observation.
Keep a persistent register with stable rule_id values and revise it when evidence changes.
The absence of a direct causal test means a rule is at most a tentative hypothesis.
This PILOT has no external statistical verification: decision MUST be "continue".
Do NOT answer "final". Do NOT claim to have solved the system.
Starting at step 1, you MUST propose at least one testable tentative hypothesis
based on the observed changes. Even a weak hypothesis is useful when confidence
is low and it explicitly describes how it could be falsified.
At step 0 you may return an empty rules array, because there is no time evolution.
If rules is empty, global_confidence MUST be 0.0.
Return only valid JSON matching the schema. Keep descriptions short.
Never copy a known textbook explanation without support from the observations.'''


class GenerationValidationError(ValueError):
    """A completion failed structural or basic scientific validation."""


def parse_response(raw_text: str, finish_reason: str | None,
                   output_token_count: int, max_output_tokens: int,
                   *, step: int | None = None) -> Hypotheses:
    if finish_reason == 'length':
        raise GenerationValidationError(
            f'Output token limit reached ({output_token_count}/{max_output_tokens}); JSON may be truncated'
        )
    try:
        result = Hypotheses.model_validate_json(raw_text)
    except ValidationError as exc:
        raise GenerationValidationError(
            f'Invalid structured JSON (finish_reason={finish_reason!r}; '
            f'{output_token_count}/{max_output_tokens} tokens)'
        ) from exc

    # These are correctness checks for the OBSERVATION pilot, not deductions.
    if result.decision != 'continue':
        raise GenerationValidationError('Premature decision="final"; pilot has no statistical verification')
    if not result.rules and result.global_confidence > 0.0:
        raise GenerationValidationError('Nonzero confidence with no hypotheses')
    if step is not None and step >= 1 and not result.rules:
        raise GenerationValidationError('No testable hypothesis after observing transitions')
    return result


def count_template_tokens(rendered: Any) -> int:
    """Avoid the len(BatchEncoding)==2 bug in Transformers 5 tokenization.

    The output can be list[int], nested lists, a mapping, or BatchEncoding.
    """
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
            raise ValueError('Expected a single prompt, got a batch')
        ids = ids[0]
    return len(ids)


def observed_changes(previous: dict | None, current: dict) -> dict:
    """All observed agent transitions; compact columnar encoding saves context.

    Each row covers one agent. Derived quantities are public kinematics, not
    hidden coefficients or forces. No agent is sampled or omitted.
    """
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


class SilentListener:
    def __init__(self, model_name: str, max_model_len: int = 4096,
                 max_output_tokens: int = 1024, gpu_memory_utilization: float = 0.78,
                 seed: int = 42):
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        self.max_model_len = max_model_len
        self.max_output_tokens = max_output_tokens
        self.last_raw_text: str | None = None
        self.last_usage: dict | None = None
        self.last_attempts: list[dict] = []
        self.engine = LLM(
            model=model_name,
            dtype='float16',
            max_model_len=max_model_len,
            max_num_seqs=1,
            enforce_eager=True,
            gpu_memory_utilization=gpu_memory_utilization,
            language_model_only=True,
            trust_remote_code=False,
            seed=seed,
        )
        self.sampling = SamplingParams(
            temperature=0.0,
            max_tokens=max_output_tokens,
            structured_outputs=StructuredOutputsParams(json=Hypotheses.model_json_schema()),
        )

    def observe(self, snapshot: dict, previous: Hypotheses | None,
                previous_snapshot: dict | None = None):
        self.last_raw_text = None
        self.last_usage = None
        self.last_attempts = []
        hypothesis_register = previous.model_dump_json() if previous else 'null'
        snapshot_json = json.dumps(snapshot, separators=(',', ':'), ensure_ascii=False)
        changes_json = json.dumps(observed_changes(previous_snapshot, snapshot),
                                  separators=(',', ':'), ensure_ascii=False)
        step = snapshot['step']
        base_message = (
            f'Step: {step}\n'
            'Existing hypotheses (null means first observation):\n' + hypothesis_register +
            '\nFULL CURRENT SNAPSHOT (no missing agents):\n' + snapshot_json +
            '\nDERIVED CHANGES FROM PREVIOUS STEP (all agents):\n' + changes_json +
            '\nPropose or revise testable hypotheses. Treat observed data as evidence, not proof. '
            'At this stage there are no statistical verification results.'
        )
        retry_note = ''
        for attempt in range(2):
            messages = [
                {'role': 'system', 'content': SYSTEM_PROMPT},
                {'role': 'user', 'content': base_message + retry_note},
            ]
            # Counter: use actual number of IDs, not len(BatchEncoding) == 2.
            tokenizer = self.engine.get_tokenizer()
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                enable_thinking=False, return_dict=False,
            )
            preflight_tokens = count_template_tokens(rendered)
            if preflight_tokens + self.max_output_tokens > self.max_model_len:
                raise ValueError(
                    f'Complete observation does not fit: {preflight_tokens} prompt + '
                    f'{self.max_output_tokens} reserved output > {self.max_model_len} context. '
                    'Nothing was truncated; reduce test population or use compatible hardware with longer context.'
                )
            started = time.perf_counter()
            output = self.engine.chat(
                messages, sampling_params=self.sampling,
                chat_template_kwargs={'enable_thinking': False}, use_tqdm=False,
            )[0]
            elapsed = time.perf_counter() - started
            generation = output.outputs[0]
            raw = generation.text
            actual_prompt_tokens = len(output.prompt_token_ids) if output.prompt_token_ids is not None else preflight_tokens
            usage = {
                'input_tokens': actual_prompt_tokens,
                'output_tokens': len(generation.token_ids),
                'latency_seconds': round(elapsed, 3),
                'finish_reason': generation.finish_reason,
                'attempt': attempt + 1,
            }
            self.last_raw_text = raw
            self.last_usage = usage
            record = {'attempt': attempt + 1, 'raw': raw, 'usage': usage}
            self.last_attempts.append(record)
            try:
                hypotheses = parse_response(raw, generation.finish_reason,
                                            len(generation.token_ids), self.max_output_tokens,
                                            step=step)
                return hypotheses, raw, usage
            except GenerationValidationError as err:
                record['validation_error'] = str(err)
                if attempt == 1:
                    raise GenerationValidationError(
                        f'Model failed scientific validation on both attempts at step {step}. '
                        f'Last issue: {err}. See raw_generations.jsonl.'
                    ) from err
                retry_note = (
                    '\nCORRECTION REQUIRED: Your last response was invalid: ' + str(err) +
                    '\nReturn decision="continue". At step 0, if no temporal evidence, '
                    'use global_confidence=0 with rules=[]. From step 1, propose >=1 '
                    'tentative falsifiable hypothesis grounded in observed changes. '
                    'Do not report high confidence without evidence.'
                )
        raise AssertionError('Unreachable')
