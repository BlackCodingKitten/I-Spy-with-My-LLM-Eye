"""Local offline vLLM observer: complete snapshot + persistent hypotheses."""
from __future__ import annotations

import json
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Rule(BaseModel):
    model_config = ConfigDict(extra='forbid')
    rule_id: str = Field(description='Stable short identifier reused when a rule is revised')
    natural_language: str
    mathematical_law: str = Field(description='Equation in plain text, or unknown')
    confidence: float = Field(ge=0.0, le=1.0)
    status: Literal['tentative', 'supported', 'rejected']
    evidence: str
    proposed_test: str


class Hypotheses(BaseModel):
    model_config = ConfigDict(extra='forbid')
    decision: Literal['continue', 'final']
    global_confidence: float = Field(ge=0.0, le=1.0)
    rules: list[Rule] = Field(max_length=3)

    @model_validator(mode='after')
    def unique_ids(self):
        ids = [rule.rule_id for rule in self.rules]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate rule IDs in the response')
        return self


SYSTEM_PROMPT = '''You are the Silent Listener in a controlled scientific experiment.
You observe a 2D multi-agent system from outside. You do NOT control agents.
You do not have access to the simulation's source code, rules or hidden parameters.
At each time step, you receive an exhaustive snapshot of EVERY agent, including
positions, directions, velocities, display colors, and current perceived neighbors.
Make falsifiable hypotheses about the underlying update mechanisms.
Preserve and revise prior hypotheses using the SAME rule_id where appropriate.
Do not assume that correlations establish causality. Avoid unjustified certainty.
The numerical values in the observations are rounded for compact presentation.
Return JSON matching the requested schema, with no additional text.
Use at most THREE hypotheses. If evidence is insufficient, report uncertainty.
Do not assert a rule is proven merely because it fits a few observations.'''


class SilentListener:
    def __init__(self, model_name: str, max_model_len: int = 4096,
                 max_output_tokens: int = 640, gpu_memory_utilization: float = 0.78,
                 seed: int = 42):
        # Lazy import so Mesa simulation-only checks do not depend on CUDA/vLLM.
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        self.max_model_len = max_model_len
        self.max_output_tokens = max_output_tokens
        self.engine = LLM(
            model=model_name,
            dtype='float16',
            max_model_len=max_model_len,
            max_num_seqs=1,
            enforce_eager=True,
            gpu_memory_utilization=gpu_memory_utilization,
            language_model_only=True,  # Qwen3.5 is multimodal; pilot supplies text only.
            trust_remote_code=False,
            seed=seed,
        )
        self.sampling = SamplingParams(
            temperature=0.0,
            max_tokens=max_output_tokens,
            structured_outputs=StructuredOutputsParams(json=Hypotheses.model_json_schema()),
        )

    def observe(self, snapshot: dict, previous: Hypotheses | None):
        previous_json = (
            previous.model_dump_json(exclude_none=True)
            if previous is not None else 'None: this is the first observation.'
        )
        snapshot_json = json.dumps(snapshot, separators=(',', ':'), ensure_ascii=False)
        messages = [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': (
                'Current persistent hypothesis register:\n' + previous_json +
                '\n\nComplete current snapshot (all agents, no omissions):\n' + snapshot_json +
                '\n\nUpdate the register. This is observation, not statistical verification.'
            )},
        ]

        tokenizer = self.engine.get_tokenizer()
        token_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        input_tokens = len(token_ids)
        if input_tokens + self.max_output_tokens > self.max_model_len:
            raise ValueError(
                f'Full observation does not fit model context: {input_tokens} input + '
                f'{self.max_output_tokens} output > {self.max_model_len} configured tokens. '
                'No agents or fields have been truncated. Increase max_model_len / reduce '
                'pilot population on compatible hardware.'
            )

        started = time.perf_counter()
        output = self.engine.chat(
            messages,
            sampling_params=self.sampling,
            chat_template_kwargs={'enable_thinking': False},
            use_tqdm=False,
        )[0]
        elapsed = time.perf_counter() - started
        raw_text = output.outputs[0].text
        result = Hypotheses.model_validate_json(raw_text)
        usage = {
            'input_tokens': input_tokens,
            'output_tokens': len(output.outputs[0].token_ids),
            'latency_seconds': round(elapsed, 3),
            'finish_reason': output.outputs[0].finish_reason,
        }
        return result, raw_text, usage
