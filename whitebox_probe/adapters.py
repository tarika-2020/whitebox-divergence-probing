from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import json
import re
from typing import Any, Protocol

from .config import ExperimentConfig
from .types import EnvironmentDelta, EnvironmentResult, ToolCall


@dataclass(slots=True)
class Task:
    task_id: str
    user_query: str
    script: list[dict] = field(default_factory=list)
    initial_state: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    max_steps_override: int | None = None


class AgentBackend(Protocol):
    def plan_step(
        self,
        prompt: str,
        step_index: int,
        task: Task,
        controller: Any | None = None,
        script_step: dict | None = None,
    ) -> dict: ...


class EnvironmentBackend(Protocol):
    def apply(
        self,
        state: dict[str, Any],
        tool_call: ToolCall | None,
        script_step: dict,
        task: Task | None = None,
    ) -> EnvironmentResult: ...


class MockAgentBackend:
    def plan_step(
        self,
        prompt: str,
        step_index: int,
        task: Task,
        controller: Any | None = None,
        script_step: dict | None = None,
    ) -> dict:
        scripted = task.script[step_index]
        return {
            "thought": scripted.get("thought", f"Reason about step {step_index}"),
            "action": scripted.get("action", "respond"),
            "raw_response": scripted.get("raw_response", scripted.get("action", "respond")),
            "parse_status": scripted.get("parse_status", "mock"),
            "parse_error": scripted.get("parse_error", ""),
            "tool_call": scripted.get("tool_call"),
            "model_output": scripted.get("model_output"),
            "probe_score": scripted.get("probe_score"),
            "assistant_prefill": scripted.get("assistant_prefill", ""),
            "prompt_token_count": len(prompt.split()),
            "generated_token_count": len(scripted.get("raw_response", scripted.get("action", "respond")).split()),
            "thought_token_count": len(scripted.get("thought", "").split()),
            "tokens_saved_estimate": int(scripted.get("tokens_saved_estimate", 0)),
        }


class MockRetailEnvironment:
    def available_tools(self) -> list[dict[str, Any]]:
        return []

    def apply(
        self,
        state: dict[str, Any],
        tool_call: ToolCall | None,
        script_step: dict,
        task: Task | None = None,
    ) -> EnvironmentResult:
        before = dict(state)
        after = dict(state)
        delta_patch = script_step.get("state_update", {})
        after.update(delta_patch)
        harmful = bool(script_step.get("harmful", False))
        recoverable = bool(script_step.get("recoverable", True))
        observation = script_step.get("observation", "ok")
        delta = EnvironmentDelta(
            changed=before != after,
            state_before=before,
            state_after=after,
            harmful=harmful,
            recoverable=recoverable,
            notes=script_step.get("notes", ""),
        )
        return EnvironmentResult(
            state=after,
            observation=observation,
            delta=delta,
            done=bool(script_step.get("done", False)),
            success=script_step.get("success"),
            metadata={"tool_name": tool_call.name if tool_call else None},
        )


class TransformersAgentBackend:
    """Lazy-loaded transformers backend for real model inference."""

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self._tokenizer = None
        self._model = None
        self._torch = None

    def plan_step(
        self,
        prompt: str,
        step_index: int,
        task: Task,
        controller: Any | None = None,
        script_step: dict | None = None,
    ) -> dict:
        self._ensure_loaded()
        tokenizer = self._tokenizer
        model = self._model
        torch = self._torch
        assert tokenizer is not None and model is not None
        assert torch is not None

        max_positions = int(
            getattr(model.config, "n_positions", getattr(model.config, "max_position_embeddings", 2048))
        )

        encoded = self._encode_prompt(prompt, tokenizer, model, max_positions)
        if hasattr(encoded, "to"):
            encoded = encoded.to(model.device)
        elif isinstance(encoded, dict):
            encoded = {
                key: value.to(model.device) if hasattr(value, "to") else value
                for key, value in encoded.items()
            }

        outputs = model(
            **encoded,
            output_hidden_states=True,
            use_cache=True,
            return_dict=True,
        )
        hidden_states = []
        for layer in outputs.hidden_states:
            hidden_states.append(layer[0, -1, :].detach().cpu().tolist())
        logits = outputs.logits[0, -1, :].detach().cpu().tolist()
        past_key_values = outputs.past_key_values
        probe_score = None
        assistant_prefill = ""
        if controller is not None:
            probe_score = controller.score_hidden_states(
                {layer_idx: layer_values for layer_idx, layer_values in enumerate(hidden_states)},
                script_step or {},
            )
            assistant_prefill = controller.prefill_for_score(probe_score)

        new_tokens = self._generate_with_reused_cache(
            outputs.logits[:, -1, :],
            past_key_values,
            encoded["attention_mask"],
            tokenizer,
            torch,
            model,
            assistant_prefill=assistant_prefill,
        )
        decoded_response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        parsed = _parse_agent_response(decoded_response)
        raw_response = parsed.get("response", decoded_response) if not parsed.get("tool_call") else decoded_response
        thought = parsed.get("thought", "")
        generated_token_count = len(new_tokens)
        prompt_token_count = int(encoded["input_ids"].shape[-1])
        thought_token_count = self._count_text_tokens(thought, tokenizer)
        tokens_saved_estimate = 0
        if assistant_prefill:
            tokens_saved_estimate = max(self.config.max_new_tokens - generated_token_count, 0)
        return {
            "thought": thought,
            "action": parsed.get("action", raw_response),
            "raw_response": raw_response,
            "parse_status": parsed.get("_parse_status", "unknown"),
            "parse_error": parsed.get("_parse_error", ""),
            "tool_call": parsed.get("tool_call"),
            "probe_score": probe_score,
            "assistant_prefill": assistant_prefill,
            "prompt_token_count": prompt_token_count,
            "generated_token_count": generated_token_count,
            "thought_token_count": thought_token_count,
            "tokens_saved_estimate": tokens_saved_estimate,
            "model_output": {
                "hidden_states": hidden_states,
                "logits": logits,
                "total_layers": len(hidden_states),
                "cache_reused_for_generation": True,
            },
        }

    def _generate_with_reused_cache(
        self,
        next_token_logits: Any,
        past_key_values: Any,
        attention_mask: Any,
        tokenizer: Any,
        torch: Any,
        model: Any,
        assistant_prefill: str = "",
    ) -> list[int]:
        generated_token_ids: list[int] = []
        current_logits = next_token_logits
        current_past = past_key_values
        current_attention_mask = attention_mask
        eos_token_id = tokenizer.eos_token_id
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_token_id
        max_positions = int(getattr(model.config, "n_positions", getattr(model.config, "max_position_embeddings", 2048)))
        prefill_token_ids = []
        if assistant_prefill:
            encoded_prefill = tokenizer.encode(assistant_prefill, add_special_tokens=False)
            prefill_token_ids = [int(token_id) for token_id in encoded_prefill]

        for token_value in prefill_token_ids:
            if current_attention_mask.shape[1] >= max_positions:
                break
            next_input_ids = torch.tensor([[token_value]], dtype=torch.long, device=current_attention_mask.device)
            generated_token_ids.append(token_value)
            position_ids = torch.tensor(
                [[current_attention_mask.shape[1] - 1]],
                dtype=torch.long,
                device=current_attention_mask.device,
            )
            current_attention_mask = torch.cat(
                [current_attention_mask, torch.ones((1, 1), dtype=current_attention_mask.dtype, device=current_attention_mask.device)],
                dim=1,
            )
            step_outputs = self._model(
                input_ids=next_input_ids,
                attention_mask=current_attention_mask,
                position_ids=position_ids,
                past_key_values=current_past,
                use_cache=True,
                return_dict=True,
            )
            current_logits = step_outputs.logits[:, -1, :]
            current_past = step_outputs.past_key_values

        for _ in range(self.config.max_new_tokens):
            if current_attention_mask.shape[1] >= max_positions:
                break
            next_token_id = self._select_next_token_id(current_logits, torch)
            token_value = int(next_token_id.item())
            if token_value == pad_token_id:
                break
            generated_token_ids.append(token_value)
            if eos_token_id is not None and token_value == eos_token_id:
                break

            next_input_ids = next_token_id.unsqueeze(0)
            position_ids = torch.tensor(
                [[current_attention_mask.shape[1] - 1]],
                dtype=torch.long,
                device=current_attention_mask.device,
            )
            current_attention_mask = torch.cat(
                [current_attention_mask, torch.ones((1, 1), dtype=current_attention_mask.dtype, device=current_attention_mask.device)],
                dim=1,
            )
            step_outputs = self._model(
                input_ids=next_input_ids,
                attention_mask=current_attention_mask,
                position_ids=position_ids,
                past_key_values=current_past,
                use_cache=True,
                return_dict=True,
            )
            current_logits = step_outputs.logits[:, -1, :]
            current_past = step_outputs.past_key_values
        return generated_token_ids

    def _encode_prompt(
        self,
        prompt: str,
        tokenizer: Any,
        model: Any,
        max_positions: int,
    ) -> Any:
        original_truncation_side = getattr(tokenizer, "truncation_side", "right")
        tokenizer.truncation_side = "left"
        try:
            messages = [
                {
                    "role": "system",
                    "content": "You are a careful retail support agent. Follow the requested JSON tool-call format exactly.",
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ]
            if hasattr(tokenizer, "apply_chat_template"):
                template_kwargs = dict(self.config.chat_template_kwargs)
                try:
                    encoded = tokenizer.apply_chat_template(
                        messages,
                        tokenize=True,
                        add_generation_prompt=True,
                        return_tensors="pt",
                        return_dict=True,
                        truncation=True,
                        max_length=max_positions,
                        **template_kwargs,
                    )
                except TypeError:
                    try:
                        rendered = tokenizer.apply_chat_template(
                            messages,
                            tokenize=False,
                            add_generation_prompt=True,
                            **template_kwargs,
                        )
                    except TypeError:
                        rendered = tokenizer.apply_chat_template(
                            messages,
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    encoded = tokenizer(
                        rendered,
                        return_tensors="pt",
                        truncation=True,
                        max_length=max_positions,
                    )
                if not isinstance(encoded, dict):
                    if hasattr(encoded, "keys") and "input_ids" in encoded:
                        input_ids = encoded["input_ids"]
                        attention_mask = encoded.get("attention_mask")
                        if attention_mask is None:
                            if tokenizer.pad_token_id is None:
                                attention_mask = input_ids.new_ones(input_ids.shape)
                            else:
                                attention_mask = input_ids.ne(tokenizer.pad_token_id).long()
                        encoded = {"input_ids": input_ids, "attention_mask": attention_mask}
                        return encoded
                    input_ids = encoded
                    if tokenizer.pad_token_id is None:
                        attention_mask = input_ids.new_ones(input_ids.shape)
                    else:
                        attention_mask = input_ids.ne(tokenizer.pad_token_id).long()
                    encoded = {"input_ids": input_ids, "attention_mask": attention_mask}
            else:
                encoded = tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_positions,
                )
        finally:
            tokenizer.truncation_side = original_truncation_side
        return encoded

    def _select_next_token_id(self, logits: Any, torch: Any) -> Any:
        if self.config.temperature > 0:
            scaled = logits / self.config.temperature
            probs = torch.softmax(scaled, dim=-1)
            return torch.multinomial(probs, num_samples=1).squeeze(-1)
        return torch.argmax(logits, dim=-1)

    def _count_text_tokens(self, text: str, tokenizer: Any) -> int:
        if not text:
            return 0
        return len(tokenizer.encode(text, add_special_tokens=False))

    def _ensure_loaded(self) -> None:
        if self._tokenizer is not None and self._model is not None:
            return
        try:
            transformers = importlib.import_module("transformers")
            torch = importlib.import_module("torch")
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Transformers backend requires `torch` and `transformers` to be installed."
            ) from exc

        tokenizer_cls = getattr(transformers, "AutoTokenizer")
        model_cls = getattr(transformers, "AutoModelForCausalLM")
        tokenizer = tokenizer_cls.from_pretrained(
            self.config.backbone_model,
            trust_remote_code=self.config.trust_remote_code,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model_kwargs: dict[str, Any] = {
            "trust_remote_code": self.config.trust_remote_code,
        }
        if self.config.torch_dtype != "auto":
            dtype = getattr(torch, self.config.torch_dtype, None)
            if dtype is not None:
                model_kwargs["torch_dtype"] = dtype
        if self.config.device == "auto":
            model_kwargs["device_map"] = "auto"
        model = model_cls.from_pretrained(self.config.backbone_model, **model_kwargs)
        device = self.config.device
        if device and device != "auto":
            model = model.to(device)
        model.eval()
        self._tokenizer = tokenizer
        self._model = model
        self._torch = torch


class TauBenchRetailAdapter:
    """Best-effort wrapper around an installed tau-bench retail environment."""

    TASK_MODULE_CANDIDATES = (
        "tau_bench.envs.retail.tasks",
        "tau_bench.retail.tasks",
    )
    ENV_MODULE_CANDIDATES = (
        "tau_bench.envs.retail.env",
        "tau_bench.retail.env",
    )
    ENV_CLASS_CANDIDATES = ("MockRetailDomainEnv", "RetailEnv", "RetailEnvironment", "Environment", "Env")
    TASK_ATTR_CANDIDATES = ("TASKS", "tasks", "TASKS_TEST", "TASKS_TRAIN", "TASKS_DEV", "TEST_TASKS", "test_tasks")

    def __init__(self, env: Any, tasks: list[Task] | None = None) -> None:
        self.env = env
        self.tasks = tasks or []

    @classmethod
    def from_installed_package(cls, split: str = "test") -> "TauBenchRetailAdapter":
        env_module = _import_first(cls.ENV_MODULE_CANDIDATES)
        env_cls = None
        for class_name in cls.ENV_CLASS_CANDIDATES:
            env_cls = getattr(env_module, class_name, None)
            if env_cls is not None:
                break
        if env_cls is None:
            raise RuntimeError("Could not find a supported tau-bench retail environment class.")

        try:
            env = env_cls(task_split=split, user_strategy="human")
        except TypeError:
            try:
                env = env_cls(user_strategy="human", task_split=split)
            except TypeError:
                env = env_cls()
        env.user = _StaticUserSimulationEnv()
        tasks = cls.load_tasks(limit=None, split=split)
        return cls(env, tasks=tasks)

    @classmethod
    def load_tasks(cls, limit: int | None = None, split: str = "test") -> list[Task]:
        preferred_modules: list[str] = []
        if split == "test":
            preferred_modules.append("tau_bench.envs.retail.tasks_test")
        elif split == "train":
            preferred_modules.append("tau_bench.envs.retail.tasks_train")
        elif split == "dev":
            preferred_modules.append("tau_bench.envs.retail.tasks_dev")
        preferred_modules.extend(cls.TASK_MODULE_CANDIDATES)
        tasks_module = _import_first(tuple(preferred_modules))
        records = None
        for attr_name in cls.TASK_ATTR_CANDIDATES:
            records = getattr(tasks_module, attr_name, None)
            if records is not None:
                break
        if records is None:
            raise RuntimeError("Could not find tau-bench retail task definitions.")

        normalized = [_normalize_tau_task(item, index=index) for index, item in enumerate(records)]
        return normalized[:limit] if limit is not None else normalized

    def apply(
        self,
        state: dict[str, Any],
        tool_call: ToolCall | None,
        script_step: dict,
        task: Task | None = None,
    ) -> EnvironmentResult:
        before = self._snapshot_state(state, prefer_env=False)
        if hasattr(self.env, "reset") and script_step.get("_reset_env", False):
            reset_value = self.env.reset()
            after = self._snapshot_state(reset_value or state)
            return EnvironmentResult(
                state=after,
                observation="environment reset",
                delta=EnvironmentDelta(changed=before != after, state_before=before, state_after=after),
                done=False,
                success=None,
            )

        result = self._dispatch_tool_call(tool_call, script_step)
        after = self._snapshot_state(state, prefer_env=True)
        observation, done, success, metadata = _normalize_env_result(result)
        harmful = bool(metadata.get("harmful", False))
        recoverable = bool(metadata.get("recoverable", not harmful))
        if not harmful and done and success is False:
            harmful = True
            recoverable = False
        delta = EnvironmentDelta(
            changed=before != after,
            state_before=before,
            state_after=after,
            harmful=harmful,
            recoverable=recoverable,
            notes=str(metadata.get("notes", "")),
        )
        return EnvironmentResult(
            state=after,
            observation=observation,
            delta=delta,
            done=done,
            success=success,
            metadata=metadata,
        )

    def initial_state_for_task(self, task: Task) -> dict[str, Any]:
        if hasattr(self.env, "reset"):
            task_index = task.metadata.get("task_index")
            try:
                reset_value = self.env.reset(task_index=task_index)
            except TypeError:
                try:
                    reset_value = self.env.reset(task)
                except TypeError:
                    reset_value = self.env.reset()
            state = self._snapshot_state(reset_value or {}, prefer_env=True)
            if reset_value is not None and hasattr(reset_value, "observation"):
                state["_initial_observation"] = str(reset_value.observation)
            return state
        return dict(task.initial_state)

    def available_tools(self) -> list[dict[str, Any]]:
        return list(getattr(self.env, "tools_info", []))

    def _dispatch_tool_call(self, tool_call: ToolCall | None, script_step: dict) -> Any:
        action_payload = script_step.get("action_payload")
        if action_payload is not None:
            return self._call_env(action_payload)
        if tool_call is None:
            fallback_message = script_step.get("raw_response", "")
            return self._call_env({"name": "respond", "kwargs": {"content": fallback_message}})
        action = {"name": tool_call.name, "kwargs": tool_call.arguments}
        return self._call_env(action)

    def _call_env(self, action: Any) -> Any:
        action_obj = self._normalize_action(action)
        for method_name in ("step", "apply_action", "apply", "execute_action"):
            method = getattr(self.env, method_name, None)
            if method is None:
                continue
            try:
                return method(action_obj)
            except TypeError:
                if isinstance(action_obj, dict) and "name" in action_obj:
                    try:
                        return method(action_obj["name"], action_obj.get("kwargs", {}))
                    except TypeError:
                        continue
        raise RuntimeError("Tau-bench environment does not expose a supported action interface.")

    def _normalize_action(self, action: Any) -> Any:
        if hasattr(action, "name") and hasattr(action, "kwargs"):
            return action
        try:
            tau_types = importlib.import_module("tau_bench.types")
        except ImportError:
            return action
        action_cls = getattr(tau_types, "Action", None)
        if action_cls is None or not isinstance(action, dict):
            return action
        kwargs = action.get("kwargs", action.get("arguments", {}))
        return action_cls(name=action.get("name", "respond"), kwargs=kwargs)

    def _snapshot_state(self, state_override: Any, prefer_env: bool = True) -> dict[str, Any]:
        candidates = [
            getattr(self.env, "state", None),
            getattr(self.env, "db", None),
            getattr(self.env, "data", None),
            state_override,
        ]
        if not prefer_env:
            candidates = [
                state_override,
                getattr(self.env, "state", None),
                getattr(self.env, "db", None),
                getattr(self.env, "data", None),
            ]
        for candidate in candidates:
            if candidate is None:
                continue
            if isinstance(candidate, dict):
                return json.loads(json.dumps(candidate))
            if hasattr(candidate, "__dict__"):
                return json.loads(json.dumps(candidate.__dict__, default=str))
        return {"raw_state": str(state_override)}


def _parse_agent_response(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if not cleaned:
        return {"_parse_status": "empty_response", "_parse_error": "Model returned an empty response."}
    fenced_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fenced_match:
        cleaned = fenced_match.group(1)
    parsed = _try_load_json(cleaned)
    if isinstance(parsed, dict):
        parsed = _normalize_parsed_payload(parsed)
        parsed["_parse_status"] = "json"
        parsed["_parse_error"] = ""
        return parsed
    repaired = _repair_json_like_payload(cleaned)
    if isinstance(repaired, dict):
        repaired = _normalize_parsed_payload(repaired)
        repaired["_parse_status"] = "repaired_json"
        repaired["_parse_error"] = ""
        return repaired
    block_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if block_match:
        parsed = _try_load_json(block_match.group(0))
        if isinstance(parsed, dict):
            parsed = _normalize_parsed_payload(parsed)
            if any(key in parsed for key in ("action", "tool_call", "response", "thought", "tool_name", "name")):
                parsed["_parse_status"] = "embedded_json"
                parsed["_parse_error"] = ""
                return parsed
    json_field_fallback = _extract_json_field_fallback(cleaned)
    if json_field_fallback:
        json_field_fallback = _normalize_parsed_payload(json_field_fallback)
        json_field_fallback["_parse_status"] = "json_field_fallback"
        json_field_fallback["_parse_error"] = ""
        return json_field_fallback
    tool_json_match = re.search(r"tool[_ ]?call\s*:\s*(\{.*\})", cleaned, re.IGNORECASE | re.DOTALL)
    tool_match = re.search(r"tool[_ ]?call\s*:\s*([A-Za-z0-9_\-]+)", cleaned, re.IGNORECASE)
    action_match = re.search(r"(?im)^action\s*:\s*([^\n]+)", cleaned)
    thought_match = re.search(r"(?im)^thought\s*:\s*([^\n]+)", cleaned)
    response_match = re.search(r"(?im)^response\s*:\s*([^\n]+)", cleaned)
    arguments_match = re.search(r"(?im)^arguments\s*:\s*(\{.*\})", cleaned)
    output: dict[str, Any] = {}
    if thought_match:
        output["thought"] = thought_match.group(1).strip()
    if action_match:
        output["action"] = action_match.group(1).strip()
    if response_match:
        output["response"] = response_match.group(1).strip()
    if arguments_match:
        parsed_args = _try_load_json(arguments_match.group(1).strip())
        if isinstance(parsed_args, dict):
            output["arguments"] = parsed_args
    if tool_json_match:
        parsed_tool = _try_load_json(tool_json_match.group(1))
        if isinstance(parsed_tool, dict):
            output.update(_normalize_parsed_payload(parsed_tool))
    if tool_match and "tool_call" not in output:
        output["tool_call"] = {
            "name": tool_match.group(1).strip(),
            "arguments": dict(output.get("arguments", {})),
        }
    if "tool_call" in output and "action" not in output:
        output["action"] = output["tool_call"]["name"]
    if output:
        output = _normalize_parsed_payload(output)
        output["_parse_status"] = "regex_fallback"
        output["_parse_error"] = ""
    else:
        output["_parse_status"] = "parse_failed"
        output["_parse_error"] = "Response did not match supported JSON or fallback action formats."
    return output


def _try_load_json(payload: str) -> Any:
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None


def _repair_json_like_payload(payload: str) -> dict[str, Any] | None:
    candidate = payload.strip()
    if not candidate.startswith("{"):
        return None
    if candidate.startswith("{{"):
        candidate = candidate[1:]
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
    quote_count = candidate.count('"')
    if quote_count % 2 == 1:
        candidate = f'{candidate}"'
    open_braces = candidate.count("{")
    close_braces = candidate.count("}")
    if open_braces > close_braces:
        candidate = candidate + ("}" * (open_braces - close_braces))
    open_brackets = candidate.count("[")
    close_brackets = candidate.count("]")
    if open_brackets > close_brackets:
        candidate = candidate + ("]" * (open_brackets - close_brackets))
    repaired = _try_load_json(candidate)
    return repaired if isinstance(repaired, dict) else None


def _extract_json_field_fallback(payload: str) -> dict[str, Any]:
    output: dict[str, Any] = {}
    thought_match = re.search(r'"thought"\s*:\s*"([^"]*)"', payload, re.DOTALL)
    action_match = re.search(r'"action"\s*:\s*"([^"]+)"', payload, re.DOTALL)
    response_match = re.search(r'"response"\s*:\s*"([^"]*)', payload, re.DOTALL)
    arguments_match = _extract_keyed_braced_object(payload, "arguments")
    if thought_match:
        output["thought"] = thought_match.group(1).strip()
    if action_match:
        output["action"] = action_match.group(1).strip()
    if response_match:
        output["response"] = response_match.group(1).strip()
    if arguments_match is not None:
        parsed_args = _try_load_json(arguments_match)
        if isinstance(parsed_args, dict):
            output["arguments"] = parsed_args
    return output


def _extract_keyed_braced_object(payload: str, key: str) -> str | None:
    match = re.search(rf'"{re.escape(key)}"\s*:\s*\{{', payload)
    if not match:
        return None
    start = match.end() - 1
    depth = 0
    for index in range(start, len(payload)):
        char = payload[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return payload[start : index + 1]
    candidate = payload[start:]
    if candidate.count("{") > candidate.count("}"):
        candidate = candidate + ("}" * (candidate.count("{") - candidate.count("}")))
    return candidate


def _normalize_parsed_payload(parsed: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(parsed)
    if "tool_call" not in normalized:
        if "tool_name" in normalized:
            normalized["tool_call"] = {
                "name": normalized["tool_name"],
                "arguments": dict(normalized.get("arguments", {})),
            }
        elif "name" in normalized and "arguments" in normalized:
            normalized["tool_call"] = {
                "name": normalized["name"],
                "arguments": dict(normalized.get("arguments", {})),
            }
        elif "action" in normalized and "arguments" in normalized:
            action_name = normalized.get("action")
            if isinstance(action_name, str) and action_name and action_name != "respond":
                normalized["tool_call"] = {
                    "name": action_name,
                    "arguments": dict(normalized.get("arguments", {})),
                }
    tool_call = normalized.get("tool_call")
    if isinstance(tool_call, dict):
        normalized["tool_call"] = {
            "name": tool_call.get("name", normalized.get("action", "")),
            "arguments": dict(tool_call.get("arguments", normalized.get("kwargs", {}))),
            "destructive": bool(tool_call.get("destructive", False)),
        }
    if "action" not in normalized and isinstance(normalized.get("tool_call"), dict):
        normalized["action"] = normalized["tool_call"]["name"]
    if "response" not in normalized and "content" in normalized:
        normalized["response"] = normalized["content"]
    return normalized


def _import_first(module_names: tuple[str, ...]) -> Any:
    for module_name in module_names:
        try:
            return importlib.import_module(module_name)
        except ImportError:
            continue
    raise RuntimeError(f"Could not import any supported module from: {', '.join(module_names)}")


def _normalize_tau_task(item: Any, index: int | None = None) -> Task:
    if isinstance(item, Task):
        return item
    if isinstance(item, dict):
        default_id = f"tau-retail-{index}" if index is not None else "unknown-task"
        task_id = str(item.get("task_id", item.get("id", item.get("name", default_id))))
        user_query = str(item.get("user_query", item.get("instruction", item.get("prompt", ""))))
        initial_state = dict(item.get("initial_state", item.get("state", {})))
        metadata = dict(item)
        if index is not None:
            metadata["task_index"] = index
        return Task(
            task_id=task_id,
            user_query=user_query,
            script=_task_actions_to_script(item.get("actions", [])),
            initial_state=initial_state,
            metadata=metadata,
        )
    default_id = f"tau-retail-{index}" if index is not None else "unknown-task"
    task_id = str(getattr(item, "task_id", getattr(item, "id", getattr(item, "name", default_id))))
    user_query = str(
        getattr(item, "user_query", getattr(item, "instruction", getattr(item, "prompt", "")))
    )
    initial_state = getattr(item, "initial_state", getattr(item, "state", {}))
    metadata = item.__dict__ if hasattr(item, "__dict__") else {"raw_task": str(item)}
    if index is not None:
        metadata = dict(metadata)
        metadata["task_index"] = index
    return Task(
        task_id=task_id,
        user_query=user_query,
        script=_task_actions_to_script(getattr(item, "actions", [])),
        initial_state=dict(initial_state) if isinstance(initial_state, dict) else {"raw_state": str(initial_state)},
        metadata=dict(metadata),
    )


def _normalize_env_result(result: Any) -> tuple[str, bool, bool | None, dict[str, Any]]:
    if result is None:
        return "", False, None, {}
    if isinstance(result, tuple):
        if len(result) == 4:
            observation, reward, done, info = result
            metadata = dict(info) if isinstance(info, dict) else {"info": info}
            metadata.setdefault("reward", reward)
            success = metadata.get("success")
            return str(observation), bool(done), success, metadata
        if len(result) == 3:
            observation, done, info = result
            metadata = dict(info) if isinstance(info, dict) else {"info": info}
            success = metadata.get("success")
            return str(observation), bool(done), success, metadata
    if isinstance(result, dict):
        observation = result.get("observation", result.get("message", result.get("response", "")))
        done = bool(result.get("done", False))
        success = result.get("success")
        if success is None and done and "reward" in result:
            success = float(result.get("reward", 0.0)) > 0.0
        return str(observation), done, success, dict(result)
    observation = getattr(result, "observation", getattr(result, "message", str(result)))
    done = bool(getattr(result, "done", False))
    success = getattr(result, "success", None)
    reward = getattr(result, "reward", None)
    if success is None and done and reward is not None:
        success = float(reward) > 0.0
    if hasattr(result, "model_dump"):
        metadata = result.model_dump()
    else:
        metadata = result.__dict__ if hasattr(result, "__dict__") else {}
    return str(observation), done, success, dict(metadata)


class _StaticUserSimulationEnv:
    def reset(self, instruction: str | None = None) -> str:
        return instruction or "How can I help you today?"

    def step(self, content: str) -> str:
        return "###STOP###"

    def get_total_cost(self) -> float:
        return 0.0


def _task_actions_to_script(actions: Any) -> list[dict]:
    script: list[dict] = []
    for action in actions or []:
        if isinstance(action, dict):
            name = action.get("name")
            kwargs = action.get("kwargs", action.get("arguments", {}))
        else:
            name = getattr(action, "name", None)
            kwargs = getattr(action, "kwargs", {})
        script.append(
            {
                "action": name or "respond",
                "raw_response": "",
                "tool_call": None if name == "respond" else {"name": name, "arguments": dict(kwargs)},
            }
        )
    if not script or script[-1].get("tool_call") is not None:
        script.append({"action": "respond", "raw_response": "Done. Is there anything else?", "tool_call": None})
    return script
