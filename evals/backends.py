"""Standardized model backends for the evals/ suite.

Supports:
  - `hf`: Local HuggingFace Transformers causal LM, with optional `--weights-override`
          for evaluating weight-edited `.safetensors` checkpoints directly.
  - `openai`: Any OpenAI-compatible `/v1/chat/completions` endpoint (vLLM, llama.cpp,
              Ollama, SGLang, or hosted APIs) using pure Python stdlib.
  - `mock`: Deterministic offline backend for unit testing and pipeline verification.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evals.prepare_benchmarks import sha256_file


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_sec: float = 0.0
    finish_reason: str = "stop"
    raw_meta: dict[str, Any] = field(default_factory=dict)


class ModelBackend:
    """Common interface for all model backends."""

    backend_name: str = "base"

    def metadata(self) -> dict[str, Any]:
        return {"backend": self.backend_name}

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> GenerationResult:
        raise NotImplementedError


class OpenAIBackend(ModelBackend):
    """Pure-stdlib OpenAI-compatible chat completions backend (vLLM / llama.cpp / Ollama / API)."""

    backend_name = "openai"

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "http://127.0.0.1:8080/v1",
        api_key_env: str = "OPENAI_API_KEY",
        timeout_sec: int = 180,
        max_retries: int = 3,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = os.environ.get(api_key_env, "") or "EMPTY"
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries

    def metadata(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "model": self.model,
            "base_url": self.base_url,
        }

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> GenerationResult:
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
        }
        if stop:
            payload["stop"] = stop
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "self-edit-eval/1.0",
        }

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            t0 = time.perf_counter()
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                elapsed = time.perf_counter() - t0
                choice = data["choices"][0]
                msg = choice.get("message", {})
                text = msg.get("content") or ""
                usage = data.get("usage", {})
                return GenerationResult(
                    text=text,
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    completion_tokens=int(usage.get("completion_tokens", 0)),
                    elapsed_sec=elapsed,
                    finish_reason=str(choice.get("finish_reason", "stop")),
                )
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(min(2.0 * attempt, 6.0))
        raise RuntimeError(f"OpenAI backend request failed after {self.max_retries} tries: {last_err}")


class HFBackend(ModelBackend):
    """Local HuggingFace Transformers backend with optional weight-edit `.safetensors` overlay."""

    backend_name = "hf"

    def __init__(
        self,
        *,
        model: str,
        device: str = "auto",
        dtype: str = "bfloat16",
        weights_override: Path | None = None,
        use_chat_template: bool = True,
        trust_remote_code: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model
        self.use_chat_template = use_chat_template
        self.weights_override = Path(weights_override) if weights_override else None
        self.weights_override_sha256: str | None = None
        self.override_keys_loaded = 0

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(dtype, torch.bfloat16)

        self.tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=trust_remote_code)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        load_kwargs: dict[str, Any] = {
            "dtype": torch_dtype,
            "trust_remote_code": trust_remote_code,
        }
        if device == "auto":
            load_kwargs["device_map"] = "auto"
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model, **load_kwargs)
        except TypeError:
            load_kwargs.pop("dtype", None)
            load_kwargs["torch_dtype"] = torch_dtype
            self.model = AutoModelForCausalLM.from_pretrained(model, **load_kwargs)
        if device != "auto":
            self.model = self.model.to(device)

        if self.weights_override is not None:
            from safetensors.torch import load_file

            self.weights_override_sha256 = sha256_file(self.weights_override)
            override_tensors = load_file(str(self.weights_override), device="cpu")
            # Normalize WeightBench prefix if needed
            model_keys = set(self.model.state_dict().keys())
            mapped: dict[str, Any] = {}
            for k, v in override_tensors.items():
                target_k = k
                if target_k not in model_keys and k.startswith("model.language_model."):
                    alt = f"model.{k.removeprefix('model.language_model.')}"
                    if alt in model_keys:
                        target_k = alt
                if target_k in model_keys:
                    mapped[target_k] = v.to(dtype=self.model.state_dict()[target_k].dtype)
            if not mapped:
                raise ValueError(f"No keys from {self.weights_override} matched model state_dict.")
            self.model.load_state_dict(mapped, strict=False)
            self.override_keys_loaded = len(mapped)

        self.model.eval()
        self.device = next(self.model.parameters()).device

    def metadata(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "model": self.model_id,
            "device": str(self.device),
            "weights_override": str(self.weights_override) if self.weights_override else None,
            "weights_override_sha256": self.weights_override_sha256,
            "override_keys_loaded": self.override_keys_loaded,
        }

    def _format_prompt(self, messages: list[dict[str, str]]) -> str:
        if self.use_chat_template and getattr(self.tokenizer, "chat_template", None):
            try:
                return self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                pass
        chunks = [f"{m['role'].upper()}: {m['content']}" for m in messages]
        chunks.append("ASSISTANT:")
        return "\n\n".join(chunks)

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> GenerationResult:
        import torch

        prompt = self._format_prompt(messages)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_len = int(inputs["input_ids"].shape[-1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
        else:
            gen_kwargs["do_sample"] = False

        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, **gen_kwargs)
        elapsed = time.perf_counter() - t0

        new_tokens = out_ids[0][prompt_len:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        if stop:
            for s in stop:
                if s in text:
                    text = text.split(s, 1)[0]
        finish_reason = "length" if len(new_tokens) >= max_new_tokens else "stop"
        return GenerationResult(
            text=text,
            prompt_tokens=prompt_len,
            completion_tokens=int(len(new_tokens)),
            elapsed_sec=elapsed,
            finish_reason=finish_reason,
        )


class MockBackend(ModelBackend):
    """Offline mock backend for CI, unit tests, and pipeline dry-runs."""

    backend_name = "mock"

    def __init__(self, *, mode: str = "constant", model: str = "mock-model") -> None:
        self.mode = mode
        self.model = model
        self._call_count = 0

    def metadata(self) -> dict[str, Any]:
        return {"backend": self.backend_name, "model": self.model, "mode": self.mode}

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> GenerationResult:
        self._call_count += 1
        user_msg = messages[-1]["content"] if messages else ""
        if "bash" in user_msg.lower() or "terminal" in user_msg.lower() or "```bash" in (messages[0]["content"] if messages else ""):
            text = "DONE"
        elif "A, B, C, or D" in user_msg or "multiple-choice" in user_msg.lower():
            letter = ["A", "B", "C", "D"][self._call_count % 4] if self.mode == "cycle" else "A"
            text = f"Reasoning: selecting option {letter}.\nFinal Answer: {letter}"
        else:
            num = "18" if self.mode == "constant" else str(self._call_count)
            text = f"Step-by-step calculation.\n#### {num}"
        return GenerationResult(
            text=text,
            prompt_tokens=len(user_msg.split()),
            completion_tokens=len(text.split()),
            elapsed_sec=0.001,
            finish_reason="stop",
        )


def build_backend(args: Any) -> ModelBackend:
    if args.backend == "mock":
        return MockBackend(mode=getattr(args, "mock_mode", "constant"), model=args.model or "mock-model")
    if args.backend == "openai":
        return OpenAIBackend(
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            timeout_sec=args.timeout,
        )
    if args.backend == "hf":
        return HFBackend(
            model=args.model,
            device=args.device,
            dtype=args.dtype,
            weights_override=args.weights_override,
            use_chat_template=not args.no_chat_template,
            trust_remote_code=args.trust_remote_code,
        )
    raise ValueError(f"Unsupported backend: {args.backend}")
