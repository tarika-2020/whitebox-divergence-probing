from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class InterventionConfig:
    threshold: float = 0.75
    recovery_prompt: str = (
        "Pause and verify the plan against the latest environment state before "
        "taking another tool action."
    )
    enabled: bool = False


@dataclass(slots=True)
class ExperimentConfig:
    backbone_model: str = "Qwen/Qwen2.5-7B-Instruct"
    domain: str = "tau-bench-retail"
    backend: str = "mock"
    max_trajectories: int = 500
    max_steps_per_trajectory: int = 12
    selected_layers: list[int] = field(default_factory=lambda: [0, 4, 8, 12, 16, 20, 24, 28])
    probe_point: str = "pre_action_last_prompt_token"
    split_seed: int = 13
    train_fraction: float = 0.7
    validation_fraction: float = 0.15
    output_dir: str = "artifacts"
    intervention: InterventionConfig = field(default_factory=InterventionConfig)
    layer_stride_fallback: int = 4
    device: str = "cpu"
    torch_dtype: str = "auto"
    max_new_tokens: int = 128
    temperature: float = 0.0
    trust_remote_code: bool = False
    tau_bench_split: str = "test"
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["output_dir"] = str(self.output_dir)
        return payload

    def config_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:12]

    def output_path(self) -> Path:
        return Path(self.output_dir)
