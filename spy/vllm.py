import inspect
import os
import re
from pathlib import Path

import torch
from vllm import LLM, SamplingParams
from vllm.config import ReasoningConfig


def _build_structured_outputs(json_schema: dict | None) -> dict:
    """Return version-compatible SamplingParams kwargs for JSON schema enforcement."""
    if json_schema is None:
        return {}
    sig = inspect.signature(SamplingParams.__init__).parameters
    if "structured_outputs" in sig:
        from vllm.sampling_params import StructuredOutputsParams
        return {"structured_outputs": StructuredOutputsParams(json=json_schema)}
    if "guided_decoding" in sig:
        from vllm.model_executor.guided_decoding.guided_fields import GuidedDecodingParams
        return {"guided_decoding": GuidedDecodingParams(json=json_schema)}
    raise RuntimeError("Installed vLLM does not expose supported structured-output configuration")


class VllmModel:
    def __init__(
        self,
        model_id: str,
        *,
        max_model_len: int = 40960,
        max_tokens: int = 12288,
        max_thinking_tokens: int = 4096,
        temperature: float = 0.6,
        top_p: float = 0.95,
        repetition_penalty: float = 1.05,
        seed: int = 42,
        enable_thinking: bool = True,
        gpu_memory_utilization: float = 0.90,
        tensor_parallel_size: int | None = None,
        dtype: str = "bfloat16",
        hf_cache_dir: str | Path | None = None,
        enforce_eager: bool = False,
        verbose: bool = True,
    ):
        name = Path(model_id).name.lower()
        if re.match(r"^qwen3\.5(?:-|$)", name):
            self.family = "qwen3.5"
        elif re.match(r"^gemma-?4(?:-|$)", name):
            self.family = "gemma4"
        else:
            raise ValueError("Only Qwen3.5 and Gemma 4 are supported")

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required - CPU fallback is disabled")
        gpu_count = torch.cuda.device_count()
        tp = gpu_count if tensor_parallel_size is None else tensor_parallel_size
        if not 1 <= tp <= gpu_count:
            raise ValueError(f"tensor_parallel_size must be between 1 and {gpu_count}")
        if max_thinking_tokens < 0 or not 0 <= temperature or not 0 < gpu_memory_utilization <= 1:
            raise ValueError("Invalid thinking, temperature, or GPU memory budget")
        if not 0 < max_tokens < max_model_len:
            raise ValueError("Require 0 < max_tokens < max_model_len")

        self.model_id = model_id
        self.max_model_len = max_model_len
        self.max_tokens = max_tokens
        self.max_thinking_tokens = max_thinking_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.seed = seed
        self.enable_thinking = enable_thinking
        self.verbose = verbose
        self.last_usage = None
        self.last_raw_output = None

        cache = hf_cache_dir or os.environ.get("HF_HOME")
        options = dict(
            model=model_id,
            dtype=dtype,
            tensor_parallel_size=tp,
            max_model_len=max_model_len,
            max_num_seqs=1,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=enforce_eager,
            seed=seed,
            generation_config="vllm",
            language_model_only=True,
        )
        if cache:
            cache_path = Path(cache)
            options["download_dir"] = str(
                cache_path if cache_path.name == "hub" else cache_path / "hub"
            )

        if self.enable_thinking:
            if self.family == "qwen3.5":
                options["reasoning_config"] = ReasoningConfig(
                    reasoning_parser="qwen3",
                    reasoning_start_str="<think>",
                    reasoning_end_str="</think>",
                )
            elif self.family == "gemma4":
                options["reasoning_config"] = ReasoningConfig(
                    reasoning_parser="gemma4",
                )

        self.model = LLM(**options)
        self.tokenizer = self.model.get_tokenizer()

    def _encode(
        self,
        messages: list[dict[str, str]],
        *,
        enable_thinking: bool | None = None,
    ) -> list[int]:
        if not messages or any(
            m.get("role") not in {"system", "user", "assistant"}
            or not isinstance(m.get("content"), str)
            for m in messages
        ):
            raise ValueError("Expected text-only chat messages")
        thinking = self.enable_thinking if enable_thinking is None else enable_thinking
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        return self.tokenizer.encode(prompt, add_special_tokens=False)

    def count_tokens(
        self,
        messages: list[dict[str, str]],
        *,
        enable_thinking: bool | None = None,
    ) -> int:
        """Count the actual input tokens, including the chat template."""
        return len(self._encode(messages, enable_thinking=enable_thinking))

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        max_thinking_tokens: int | None = None,
        enable_thinking: bool | None = None,
        json_schema: dict | None = None,
        min_output_tokens: int = 512,
    ) -> str:
        """Generate one final answer; never truncate the simulation."""
        self.last_usage = None
        self.last_raw_output = None

        thinking = self.enable_thinking if enable_thinking is None else enable_thinking
        ids = self._encode(messages, enable_thinking=thinking)
        available = self.max_model_len - len(ids)

        if max_tokens is None:
            budget = min(self.max_tokens, available)
            required_min = min(min_output_tokens, self.max_tokens)
            if budget < required_min:
                raise ValueError(
                    f"Context overflow: {len(ids)} input tokens leave only "
                    f"{available} output tokens in max_model_len={self.max_model_len}."
                )
        else:
            if max_tokens <= 0:
                raise ValueError("max_tokens must be positive")
            if max_tokens > available:
                raise ValueError(
                    f"Context overflow: {len(ids)} input + {max_tokens} output tokens "
                    f"> {self.max_model_len}. No observations were truncated."
                )
            budget = max_tokens

        think_cap = (
            self.max_thinking_tokens
            if max_thinking_tokens is None
            else max_thinking_tokens
        )
        thinking_budget = None
        if thinking and think_cap > 0 and budget >= 16:
            thinking_budget = min(think_cap, budget // 2)

        sp_kwargs = dict(
            temperature=self.temperature,
            top_p=self.top_p if self.temperature > 0 else 1.0,
            repetition_penalty=self.repetition_penalty,
            max_tokens=budget,
            seed=self.seed,
            skip_special_tokens=False,
        )
        if thinking_budget is not None:
            sp_kwargs["thinking_token_budget"] = thinking_budget
        # Never combine grammar-constrained JSON with <think> blocks
        if not thinking and json_schema is not None:
            sp_kwargs.update(_build_structured_outputs(json_schema))

        result = self.model.generate(
            [{"prompt_token_ids": ids}],
            sampling_params=SamplingParams(**sp_kwargs),
            use_tqdm=self.verbose,
        )[0].outputs[0]

        self.last_raw_output = result.text
        self.last_usage = {
            "prompt_tokens": len(ids),
            "completion_tokens": len(result.token_ids),
            "budget_tokens": budget,
            "thinking_budget": thinking_budget,
            "finish_reason": result.finish_reason,
        }
        if result.finish_reason != "stop":
            tail = repr(result.text[-160:])
            raise RuntimeError(
                f"Incomplete generation: {result.finish_reason} "
                f"(prompt={len(ids)}, completion={len(result.token_ids)}/{budget}, tail={tail})"
            )

        if self.family == "gemma4":
            from vllm.reasoning.gemma4_utils import parse_thinking_output
            answer = parse_thinking_output(result.text)["answer"]
        else:
            raw = result.text
            for marker in ("<|im_end|>", "<|endoftext|>"):
                raw = raw.rstrip().removesuffix(marker)
            raw = raw.strip()
            if thinking:
                if "</think>" in raw:
                    answer = raw.rsplit("</think>", 1)[-1].lstrip()
                elif "<think>" in raw:
                    raise RuntimeError("Unclosed Qwen thinking block")
                else:
                    answer = raw
            else:
                answer = raw

        if not answer or not answer.strip():
            raise RuntimeError("Empty final answer")
        return answer.strip()

    def generate_continuation(
        self,
        prompts: str | list[str],
        *,
        max_tokens: int | None = None,
    ) -> list[str]:
        """Compatibility helper for the original text-only prompt interface."""
        if isinstance(prompts, str):
            prompts = [prompts]
        return [
            self.generate([{"role": "user", "content": p}], max_tokens=max_tokens)
            for p in prompts
        ]