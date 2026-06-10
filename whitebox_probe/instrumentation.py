from __future__ import annotations

import math
import random
from typing import Any


def default_selected_layers(total_layers: int, stride: int = 4) -> list[int]:
    layers = list(range(0, max(total_layers, 1), max(stride, 1)))
    last = max(total_layers - 1, 0)
    if last not in layers:
        layers.append(last)
    return sorted(set(layers))


class ActivationExtractor:
    """Extracts decision-point hidden states with optional model-backed hooks."""

    def __init__(self, selected_layers: list[int] | None = None, hidden_size: int = 8) -> None:
        self.selected_layers = selected_layers or [0]
        self.hidden_size = hidden_size

    def extract(
        self,
        prompt: str,
        model_output: dict[str, Any] | None = None,
        total_layers: int | None = None,
    ) -> tuple[dict[int, list[float]], dict[str, float]]:
        if model_output and "hidden_states" in model_output:
            hidden_states = self._extract_from_model_output(model_output, total_layers)
            metrics = self._extract_probability_metrics(model_output)
            return hidden_states, metrics
        return self._extract_deterministic_fallback(prompt)

    def _extract_from_model_output(
        self, model_output: dict[str, Any], total_layers: int | None
    ) -> dict[int, list[float]]:
        hidden_states = model_output["hidden_states"]
        layer_ids = self.selected_layers
        if total_layers is not None:
            layer_ids = [layer for layer in layer_ids if layer < total_layers]
        extracted: dict[int, list[float]] = {}
        for layer in layer_ids:
            vector = hidden_states[layer]
            if hasattr(vector, "tolist"):
                vector = vector.tolist()
            extracted[layer] = [float(value) for value in vector]
        return extracted

    def _extract_probability_metrics(self, model_output: dict[str, Any]) -> dict[str, float]:
        logits = model_output.get("logits") or []
        if not logits:
            return {
                "token_entropy": 0.0,
                "action_logprob": 0.0,
                "sequence_perplexity": 0.0,
                "top_token_margin": 0.0,
            }
        probs = self._softmax([float(value) for value in logits])
        token_entropy = -sum(prob * math.log(max(prob, 1e-9)) for prob in probs)
        sorted_probs = sorted(probs, reverse=True)
        top_prob = sorted_probs[0]
        second_prob = sorted_probs[1] if len(sorted_probs) > 1 else 0.0
        action_logprob = math.log(max(top_prob, 1e-9))
        sequence_perplexity = math.exp(token_entropy)
        return {
            "token_entropy": token_entropy,
            "action_logprob": action_logprob,
            "sequence_perplexity": sequence_perplexity,
            "top_token_margin": top_prob - second_prob,
        }

    def _extract_deterministic_fallback(
        self, prompt: str
    ) -> tuple[dict[int, list[float]], dict[str, float]]:
        seed = sum(ord(ch) for ch in prompt)
        rng = random.Random(seed)
        hidden_states: dict[int, list[float]] = {}
        for layer in self.selected_layers:
            hidden_states[layer] = [rng.uniform(-1.0, 1.0) for _ in range(self.hidden_size)]
        token_entropy = 0.5 + (seed % 13) / 20.0
        action_logprob = -0.1 - (seed % 7) / 10.0
        sequence_perplexity = math.exp(token_entropy)
        return hidden_states, {
            "token_entropy": token_entropy,
            "action_logprob": action_logprob,
            "sequence_perplexity": sequence_perplexity,
            "top_token_margin": 0.05 + (seed % 5) / 20.0,
        }

    @staticmethod
    def _softmax(values: list[float]) -> list[float]:
        max_value = max(values)
        exps = [math.exp(value - max_value) for value in values]
        total = sum(exps) or 1.0
        return [value / total for value in exps]
