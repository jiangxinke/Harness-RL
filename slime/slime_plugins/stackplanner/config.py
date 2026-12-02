"""Resolved configuration for the StackPlanner plugin running on slime."""

from __future__ import annotations

import dataclasses
import enum
import json
import math
import re
from pathlib import Path
from typing import Any

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


class TrainingMode(str, enum.Enum):
    CENTRAL_ONLY = "central-only"
    SHARED_ALL_AGENTS = "shared-all-agents"


class Experiment(str, enum.Enum):
    CENTRAL_BASELINE = "A"
    ALL_AGENTS = "B"
    CAPABILITY_DECOUPLED = "C"
    BENCHMARK = "BENCHMARK"


class DecouplingScope(str, enum.Enum):
    NONE = "none"
    CENTRAL_CAPABILITY = "central-capability"
    ALL_AGENT_ACTION_OUTPUT = "all-agent-action-output"


@dataclasses.dataclass(slots=True)
class TrainingConfig:
    experiment: Experiment = Experiment.CENTRAL_BASELINE
    mode: TrainingMode = TrainingMode.CENTRAL_ONLY
    run_id: str = ""
    stackplanner_path: str = "StackPlanner2-DCCv2"
    slime_path: str = "slime"
    megatron_path: str = "../Megatron-LM"
    deer_flow_config_path: str = "configs/deerflow_search_r1_only.yaml"
    data_path: str = ""
    output_root: str = "outputs"
    hf_checkpoint: str = ""
    reference_checkpoint: str = ""
    base_checkpoint_sha256: str = ""
    tokenizer: str = ""
    frozen_model: str = ""
    frozen_base_url: str = ""
    # Leave empty for an unauthenticated local OpenAI-compatible endpoint.
    # When set, the named environment variable is required only when a frozen
    # route is actually constructed.
    frozen_api_key_env: str = ""
    # Explicit provider capability, independent of the native grammar opt-in.
    frozen_syntax_grammar_backend: str | None = None
    actor_model_name: str = "slime-actor"
    actor_base_url: str = "http://127.0.0.1:18001/v1"
    custom_generate_function: str = "slime_plugins.stackplanner.generate.generate"
    reward_post_process_function: str = "slime_plugins.stackplanner.rewards.normalize_by_episode"
    train_steps: int = 100
    algorithm: str = "grpo"
    learning_rate: float = 1e-6
    kl_coefficient: float = 0.0
    clip_epsilon: float = 0.2
    optimizer: str = "adam"
    save_interval: int = 20
    checkpoint_save_mode: str = "full"
    eval_interval: int = 0
    # Optional OLE prompt-group selection; defaults match ../OLE.
    ole_enabled: bool = False
    ole_threshold_percent: float = 0.4
    ole_k: float = 1.0
    ole_init_threshold: float = 0.0
    samples_per_prompt: int = 4
    rollout_batch_size: int = 4
    # Consumed by the native DCC train_lora host loop before an update.
    # The generic slime optimizer does not implement this optional stop gate.
    rollout_quality_limits: dict[str, float] = dataclasses.field(default_factory=dict)
    # Native train_lora.py opt-in; its checkpoint stores the consumed queue/cursor.
    question_sampling: str = "random"
    # Native standalone FSDP trainer only; do not normalize partial credit by
    # the question's own standard deviation in the classification protocol.
    advantage_protocol: str = "scalar-zscore-v1"
    temperature: float = 0.8
    top_p: float = 1.0
    # Evaluation has its own sampling protocol; retain legacy greedy defaults.
    eval_temperature: float = 0.0
    eval_top_p: float = 1.0
    eval_top_k: int | None = None
    eval_min_p: float | None = None
    enable_thinking: bool = True
    frozen_enable_thinking: bool | None = None
    # Opt in to evaluation sampling for frozen specialists during rollout.
    # Actor exploration and evaluation sampling remain independently defined.
    frozen_use_eval_sampling: bool = False
    # Optional provider repetition control for frozen specialists only. Actor
    # rollout probabilities and the GRPO likelihood calculation stay unchanged.
    frozen_repetition_penalty: float | None = None
    max_context_tokens: int = 8192
    max_response_tokens: int = 1024
    episode_timeout_seconds: int = 900
    max_iterations: int = 20
    report_recovery_max_attempts: int = 3
    delegate_recovery_max_attempts: int = 3
    capped_delegate_recovery_max_attempts: int = 2
    prefetch_public_sources: bool = False
    max_parallel_delegates: int = 1
    subagent_max_turns: int = 20
    subagent_timeout_seconds: int = 600
    adapter_host: str = "127.0.0.1"
    # Zero asks the rollout worker to bind an ephemeral local port. This is the
    # safe default when several colocated rollout workers share one host.
    adapter_port: int = 0
    sglang_router_host: str = "127.0.0.1"
    sglang_router_port: int = 30000
    # Independent RolloutManagers on one node must use disjoint 1024-port
    # engine blocks. The router has its own separately configured port.
    sglang_engine_port_base: int = 15000
    ray_address: str = "auto"
    num_nodes: int = 1
    gpus_per_node: int = 8
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    context_parallel_size: int = 1
    data_parallel_size: int = 8
    expert_parallel_size: int = 1
    rollout_num_gpus: int | None = None
    colocate: bool = False
    offload: bool = False
    fully_async: bool = True
    reward_function: str = "slime_plugins.stackplanner.rewards:deterministic_reward"
    reward_config: dict[str, Any] = dataclasses.field(default_factory=dict)
    dcc_merge: str = "off"
    # Role-specific SGLang policies can export the same scored batch to
    # independent train-only workers, each selecting its own policy/version.
    dcc_role_policies: dict[str, dict[str, str]] = dataclasses.field(default_factory=dict)
    dcc_actor_policy: str = ""
    dcc_actor_version: str = ""
    dcc_train_roles: list[str] | None = None
    dcc_credit: str = "terminal"
    dcc_benchmark_bundle: str = ""
    dcc_success_threshold: float = 1.0
    dcc_strong_episode_ids: list[str] = dataclasses.field(default_factory=list)
    dcc_strong_traces: list[str] = dataclasses.field(default_factory=list)
    dcc_strong_model: str = ""
    dcc_strong_base_url: str = ""
    dcc_strong_api_key_env: str = ""
    dcc_strong_rollouts: int = 2
    dcc_strong_concurrency: int = 4
    dcc_strong_temperature: float = 0.2
    dcc_conclusion_weight: float = 2.0
    dcc_merge_model: str | None = None
    dcc_similarity_threshold: float = 0.85
    dcc_loss_token_budget: int | None = None
    # Multi-role joint training & unified credit assignment controls.
    # Defaults preserve exact Central-only GRPO behavior.
    train_roles: list[str] | None = None
    role_loss_balance: str = "flat"
    central_loss_weight: float = 0.5
    credit_method: str = "grpo"
    credit_config: dict[str, Any] = dataclasses.field(default_factory=dict)
    record_dcc_trace: bool = False
    infrastructure_failure_policy: str = "remove"
    role_overrides: dict[str, dict[str, Any]] = dataclasses.field(default_factory=dict)
    input_key: str = "prompt"
    label_key: str = "label"
    # Optional training-only instruction prepended to the user task before a
    # production StackPlanner rollout. It is recorded in resolved_config.yaml
    # and never used by the fixed evaluation path.
    training_prompt_prefix: str = ""
    # Training-only runtime gate that narrows Central's first action to the
    # canonical sp_delegate tool. Fixed evaluation never consumes this field.
    training_force_initial_delegate: bool = False
    seed: int = 42
    data_start: int = 0
    data_limit: int = 0
    dry_run: bool = False
    rollout_only: bool = False
    train_only: bool = False
    replay_path: str = ""
    resume_from: str = ""
    log_level: str = "INFO"
    dump_trajectories: bool = True
    extra_slime_args: list[str] = dataclasses.field(default_factory=list)
    capability_decoupling: bool = False
    decoupling_scope: DecouplingScope = DecouplingScope.NONE
    capability_taxonomy_path: str = ""
    capability_probe_manifest: str = ""
    capability_layer_map: str = ""
    capability_annotator_function: str = ""
    capability_loss_function: str = ""
    capability_gradient_router_function: str = ""
    # B may explicitly collect exact all-agent production trajectories before
    # its target-model probe exists. This mode is rollout-only and can never
    # install a loss or optimizer hook.
    capability_probe_bootstrap: bool = False

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> TrainingConfig:
        values = dict(raw)
        # Accept the pre-plugin prototype key while making the resolved config
        # and every new preset describe slime's actual extension point.
        legacy_generate = values.pop("rollout_function", None)
        if legacy_generate and "custom_generate_function" not in values:
            values["custom_generate_function"] = legacy_generate
        if "mode" in values:
            values["mode"] = TrainingMode(values["mode"])
        if "experiment" in values:
            values["experiment"] = Experiment(str(values["experiment"]).upper())
        if "decoupling_scope" in values:
            values["decoupling_scope"] = DecouplingScope(values["decoupling_scope"])
        valid = {field.name for field in dataclasses.fields(cls)}
        unknown = sorted(set(values) - valid)
        if unknown:
            raise ValueError(f"Unknown training config keys: {', '.join(unknown)}")
        config = cls(**values)
        config.validate()
        return config

    @classmethod
    def load(cls, path: str | Path) -> TrainingConfig:
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        try:
            raw = json.loads(text)
        except json.JSONDecodeError:
            try:
                import yaml
            except ImportError as exc:
                raise RuntimeError(f"{path} is not JSON; install PyYAML to load YAML configuration") from exc
            raw = yaml.safe_load(text)
        if not isinstance(raw, dict):
            raise ValueError("Training configuration root must be an object")
        return cls.from_mapping(raw)

    def validate(self) -> None:
        if self.advantage_protocol not in {"scalar-zscore-v1", "classification-components-v1"}:
            raise ValueError("unsupported advantage protocol")
        if self.question_sampling not in {"random", "coverage-stratified-v1", "coverage-stratified-v2"}:
            raise ValueError("unsupported question sampling protocol")
        if self.frozen_syntax_grammar_backend not in (None, "sglang"):
            raise ValueError("frozen_syntax_grammar_backend must be None or sglang")
        if not self.run_id:
            raise ValueError("run_id must not be empty")
        if self.train_steps < 1:
            raise ValueError("train_steps must be positive")
        if self.checkpoint_save_mode not in {"full", "weights_only"}:
            raise ValueError("checkpoint_save_mode must be full or weights_only")
        if any(arg.split("=", 1)[0] == "--checkpoint-save-mode" for arg in self.extra_slime_args):
            raise ValueError("set checkpoint_save_mode through the training config or --checkpoint-save-mode")
        if self.checkpoint_save_mode == "weights_only":
            if self.resume_from:
                raise ValueError("weights_only does not support resume_from; select full to resume optimizer state")
            incompatible = {"--release-train", "--use-critic", "--save", "--save-hf", "--no-save-optim"}
            if any(arg.split("=", 1)[0] in incompatible for arg in self.extra_slime_args):
                raise ValueError("weights_only owns save paths and cannot use release-train, critic or optimizer-save overrides")
        if self.dcc_merge not in {"off", "exact", "jaccard", "embedding", "judge", "jaccard-score", "cosine", "judge-direct"}:
            raise ValueError(f"Unknown DCC merge method: {self.dcc_merge!r}")
        if self.dcc_credit not in {"terminal", "local", "conserved"}:
            raise ValueError("dcc_credit must be terminal, local, or conserved")
        if self.role_loss_balance not in {"flat", "episode-balanced"}:
            raise ValueError("role_loss_balance must be flat or episode-balanced")
        if (
            isinstance(self.central_loss_weight, bool)
            or not isinstance(self.central_loss_weight, (int, float))
            or not math.isfinite(self.central_loss_weight)
            or not 0.0 < self.central_loss_weight < 1.0
        ):
            raise ValueError("central_loss_weight must be a finite number in (0, 1)")
        if self.credit_method not in {"grpo", "gigpo", "g2po", "graphpo", "potential_rl"}:
            raise ValueError("credit_method must be one of grpo, gigpo, g2po, graphpo, potential_rl")
        if not isinstance(self.credit_config, dict):
            raise ValueError("credit_config must be a mapping")
        if not isinstance(self.record_dcc_trace, bool):
            raise ValueError("record_dcc_trace must be a boolean")
        if self.train_roles is not None and (
            not isinstance(self.train_roles, list)
            or not self.train_roles
            or any(not isinstance(role, str) or not role.strip() for role in self.train_roles)
        ):
            raise ValueError("train_roles must be a non-empty list of role names when provided")
        if not isinstance(self.dcc_strong_traces, list) or any(
            not isinstance(path, str) or not path.strip() for path in self.dcc_strong_traces
        ):
            raise ValueError("dcc_strong_traces must be a list of paths")
        if self.dcc_strong_episode_ids and (not self.dcc_strong_traces or not isinstance(self.dcc_strong_episode_ids, list)
                                          or not all(isinstance(key, str) and key for key in self.dcc_strong_episode_ids)):
            raise ValueError("dcc_strong_episode_ids requires archive paths and a list of episode IDs")
        if self.dcc_strong_traces and (self.dcc_merge == "off" or not self.dcc_benchmark_bundle):
            raise ValueError("Archived DCC references require graph merging and a benchmark bundle")
        if self.dcc_merge == "off" and self.dcc_credit != "terminal":
            raise ValueError("DCC process credit requires a team graph")
        if self.dcc_merge != "off":
            self._validate_dcc()
        if not isinstance(self.ole_enabled, bool):
            raise ValueError("ole_enabled must be a boolean")
        for name in ("ole_threshold_percent", "ole_k", "ole_init_threshold"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if not 0 < self.ole_threshold_percent <= 1:
            raise ValueError("ole_threshold_percent must be in (0, 1]")
        if self.ole_k < 0:
            raise ValueError("ole_k must not be negative")
        if self.ole_enabled:
            reserved = {"--rollout-function-path", "--rollout-data-postprocess-path", "--data-source-path", "--disable-rollout-global-dataset"}
            if any(arg.split("=", 1)[0] in reserved for arg in self.extra_slime_args):
                raise ValueError("OLE owns the rollout and postprocess hooks and requires the checkpointed global data source")
        if self.base_checkpoint_sha256 and not re.fullmatch(r"[0-9a-f]{64}", self.base_checkpoint_sha256):
            raise ValueError("base_checkpoint_sha256 must be a lowercase SHA-256 digest")
        if self.num_nodes < 1 or self.gpus_per_node < 1:
            raise ValueError("num_nodes and gpus_per_node must be positive")
        if not isinstance(self.fully_async, bool):
            raise ValueError("fully_async must be a boolean")
        if self.fully_async and self.colocate:
            raise ValueError("asynchronous training requires separate GPUs; set colocate=false or --no-colocate")
        if self.rollout_num_gpus is not None and (
            isinstance(self.rollout_num_gpus, bool)
            or not isinstance(self.rollout_num_gpus, int)
            or self.rollout_num_gpus < 1
            or self.tensor_parallel_size < 1
            or self.rollout_num_gpus % self.tensor_parallel_size
        ):
            raise ValueError("rollout_num_gpus must be positive and divisible by tensor_parallel_size")
        engine_port_limit = self.sglang_engine_port_base + 1024
        if self.sglang_engine_port_base < 1024 or engine_port_limit > 65536:
            raise ValueError("sglang_engine_port_base must reserve a complete 1024-port block within 1024..65535")
        if self.sglang_engine_port_base <= self.sglang_router_port < engine_port_limit:
            raise ValueError("sglang_router_port must not overlap this run's reserved SGLang engine-port block")
        if any(limit is not None and limit < 1 for limit in (self.subagent_max_turns, self.subagent_timeout_seconds)):
            raise ValueError("Subagent turn and timeout budgets must be positive")
        if self.max_parallel_delegates < 1:
            raise ValueError("max_parallel_delegates must be positive")
        for name in ("report_recovery_max_attempts", "delegate_recovery_max_attempts", "capped_delegate_recovery_max_attempts"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 32:
                raise ValueError(f"{name} must be an integer in 1..32")
        if self.capped_delegate_recovery_max_attempts > self.delegate_recovery_max_attempts:
            raise ValueError("capped delegate recovery budget cannot exceed the delegate recovery budget")
        if not isinstance(self.frozen_use_eval_sampling, bool):
            raise ValueError("frozen_use_eval_sampling must be a boolean")
        if self.frozen_repetition_penalty is not None:
            value = self.frozen_repetition_penalty
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("frozen_repetition_penalty must be a finite positive number")
        if not isinstance(self.prefetch_public_sources, bool):
            raise ValueError("prefetch_public_sources must be a boolean")
        if self.prefetch_public_sources and not (self.tokenizer or self.hf_checkpoint):
            raise ValueError("public source prefetch requires the actual model tokenizer")
        if self.data_start < 0 or self.data_limit < 0:
            raise ValueError("data_start and data_limit must not be negative")
        if self.rollout_batch_size < 1 or self.samples_per_prompt < 1:
            raise ValueError("rollout_batch_size and samples_per_prompt must be positive")
        limits = self.rollout_quality_limits
        allowed_limits = {
            "minimum_completion_rate",
            "maximum_empty_prediction_rate",
            "minimum_active_question_group_rate",
        }
        if not isinstance(limits, dict) or set(limits) - allowed_limits:
            raise ValueError("unsupported rollout_quality_limits")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
            for value in limits.values()
        ):
            raise ValueError("rollout_quality_limits must be finite fractions")
        if not isinstance(self.training_prompt_prefix, str):
            raise ValueError("training_prompt_prefix must be a string")
        if not isinstance(self.training_force_initial_delegate, bool):
            raise ValueError("training_force_initial_delegate must be a boolean")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        for name in ("eval_temperature", "eval_top_p", "eval_min_p"):
            value = getattr(self, name)
            if name == "eval_min_p" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            if name == "eval_temperature" and value < 0:
                raise ValueError("eval_temperature must not be negative")
            if name == "eval_top_p" and not 0 < value <= 1:
                raise ValueError("eval_top_p must be in (0, 1]")
            if name == "eval_min_p" and not 0 <= value <= 1:
                raise ValueError("eval_min_p must be in [0, 1]")
        if self.eval_top_k is not None and (isinstance(self.eval_top_k, bool) or not isinstance(self.eval_top_k, int) or (self.eval_top_k != -1 and self.eval_top_k < 1)):
            raise ValueError("eval_top_k must be -1 or a positive integer")
        if self.rollout_only and self.train_only:
            raise ValueError("rollout_only and train_only are mutually exclusive")
        if self.train_only and not self.replay_path:
            raise ValueError("train_only requires replay_path")
        if self.capability_probe_bootstrap and not (self.experiment is Experiment.ALL_AGENTS and self.rollout_only):
            raise ValueError("capability_probe_bootstrap is allowed only for experiment B rollout-only collection")
        if self.infrastructure_failure_policy not in {"remove", "retry", "fail"}:
            raise ValueError("infrastructure_failure_policy must be remove, retry, or fail")
        expected = {
            Experiment.BENCHMARK: (self.mode, False, DecouplingScope.NONE),
            Experiment.CENTRAL_BASELINE: (
                TrainingMode.CENTRAL_ONLY,
                False,
                DecouplingScope.NONE,
            ),
            # Experiment B was revised by the experiment owner on 2026-08-11:
            # every policy role shares the actor and the actor output is routed
            # through the two-route action/output runtime. Keep this in the
            # executable contract so an old non-decoupled B preset cannot be
            # launched accidentally after a handoff.
            Experiment.ALL_AGENTS: (
                TrainingMode.SHARED_ALL_AGENTS,
                True,
                DecouplingScope.ALL_AGENT_ACTION_OUTPUT,
            ),
            Experiment.CAPABILITY_DECOUPLED: (
                TrainingMode.CENTRAL_ONLY,
                True,
                DecouplingScope.CENTRAL_CAPABILITY,
            ),
        }[self.experiment]
        actual = (self.mode, self.capability_decoupling, self.decoupling_scope)
        if actual != expected:
            raise ValueError(f"experiment {self.experiment.value} requires mode={expected[0].value}, capability_decoupling={expected[1]}, and decoupling_scope={expected[2].value}")
        if self.experiment is Experiment.BENCHMARK and self.custom_generate_function.replace(":", ".") != "slime_plugins.stackplanner.benchmark_training.generate":
            raise ValueError("benchmark training requires the native benchmark_training:generate entry point")
        if self.capability_decoupling:
            from .capability.contracts import require_capability_runtime

            require_capability_runtime(self)

    def _validate_dcc(self) -> None:
        if not isinstance(self.dcc_role_policies, dict):
            raise ValueError("dcc_role_policies must map roles to policy specifications")
        policies = {}
        for role, spec in self.dcc_role_policies.items():
            if not isinstance(spec, dict) or not all(isinstance(spec.get(k), str) and spec[k].strip()
                                                     for k in ("id", "checkpoint", "sglang_url", "version")):
                raise ValueError(f"DCC policy for {role} requires id, checkpoint, sglang_url and version")
            if policies.setdefault(spec["id"], spec) != spec:
                raise ValueError(f"Conflicting routes for DCC policy {spec['id']}")
        if self.train_only and self.dcc_role_policies and not (self.dcc_actor_policy and self.dcc_actor_version):
            raise ValueError("Independent replay requires dcc_actor_policy and dcc_actor_version")
        if self.dcc_train_roles is not None and (
            not isinstance(self.dcc_train_roles, list) or not self.dcc_train_roles
            or any(not isinstance(role, str) or not role.strip() for role in self.dcc_train_roles)
        ):
            raise ValueError("dcc_train_roles must contain role names")
        if self.algorithm != "grpo" or self.custom_generate_function != "slime_plugins.stackplanner.generate.generate":
            raise ValueError("DCC requires GRPO and the production StackPlanner generator")
        if self.clip_epsilon != 0.2:
            raise ValueError("DCC uses the proposal's clipping epsilon of 0.2")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("DCC requires a positive sampling temperature")
        if min(self.max_iterations, self.max_response_tokens) < 1 or (self.dcc_loss_token_budget is not None
                and (type(self.dcc_loss_token_budget) is not int or self.dcc_loss_token_budget < 1)):
            raise ValueError("DCC requires a positive fixed response-token budget")
        if not self.train_only and not self.dcc_benchmark_bundle and self.reward_function in {
            "slime_plugins.stackplanner.rewards:deterministic_reward",
            "slime_plugins.stackplanner.rewards.deterministic_reward",
        }:
            raise ValueError("DCC requires dcc_benchmark_bundle or an explicit DCC terminal reward function")
        threshold = self.dcc_success_threshold
        if type(threshold) not in {int, float} or not 0 < threshold <= 1:
            raise ValueError("dcc_success_threshold must be in (0, 1]")
        if (not isinstance(self.dcc_strong_model, str) or not isinstance(self.dcc_strong_base_url, str)
                or bool(self.dcc_strong_model.strip()) != bool(self.dcc_strong_base_url.strip())):
            raise ValueError("DCC strong bootstrap requires both dcc_strong_model and dcc_strong_base_url")
        if self.dcc_strong_api_key_env and not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", self.dcc_strong_api_key_env):
            raise ValueError("dcc_strong_api_key_env must name an environment variable")
        if any(type(value) is not int or value < 1 for value in (self.dcc_strong_rollouts, self.dcc_strong_concurrency)):
            raise ValueError("DCC strong rollout count and concurrency must be positive integers")
        temperature = self.dcc_strong_temperature
        if type(temperature) not in {float, int} or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("dcc_strong_temperature must be finite and nonnegative")
        if self.dcc_merge in {"judge", "embedding", "cosine", "judge-direct"} and not self.dcc_merge_model:
            raise ValueError("Set dcc_merge_model to a versioned model identifier")
        if not 0 <= self.dcc_similarity_threshold <= 1 or not math.isfinite(self.dcc_conclusion_weight) or self.dcc_conclusion_weight <= 0:
            raise ValueError("Invalid team similarity threshold or conclusion weight")
        owned = {
            "--advantage-estimator", "--custom-advantage-function-path", "--custom-reward-post-process-path",
            "--custom-convert-samples-to-train-data-path", "--rollout-function-path", "--normalize-advantages",
            "--rollout-temperature", "--rollout-top-p", "--eps-clip", "--eps-clip-high", "--eps-clip-c",
            "--disable-compute-advantages-and-returns", "--loss-type", "--reward-key", "--group-rm",
            "--custom-train-sample-transform-path", "--calculate-per-token-loss", "--custom-pg-loss-reducer-function-path", "--use-opd",
        }
        conflicts = [arg for arg in self.extra_slime_args if arg.split("=", 1)[0] in owned]
        if conflicts:
            raise ValueError(f"DCC owns these Slime options: {', '.join(conflicts)}")

    @property
    def dataset_label_key(self) -> str:
        if self.dcc_merge != "off" and self.dcc_benchmark_bundle and self.label_key == "label":
            return "id"
        return self.label_key

    def as_dict(self) -> dict[str, Any]:
        raw = dataclasses.asdict(self)
        raw["mode"] = self.mode.value
        raw["experiment"] = self.experiment.value
        raw["decoupling_scope"] = self.decoupling_scope.value
        return raw

    @property
    def run_dir(self) -> Path:
        if not self.run_id:
            raise ValueError("run_id is required before resolving run_dir")
        root = Path(self.output_root).expanduser()
        if not root.is_absolute():
            root = _REPOSITORY_ROOT / root
        return root.resolve() / self.run_id
