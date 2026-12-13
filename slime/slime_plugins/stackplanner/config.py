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

_MANAGED_SLIME_OPTIONS = {
    "--actor-lora-rank", "--actor-lora-alpha", "--actor-lora-type", "--actor-lora-targets",
    "--actor-lora-dropout", "--actor-lora-sync",
    "--expected-checkpoint-iteration",
    "--export-hf-checkpoint", "--no-export-hf-checkpoint", "--checkpoint-save-mode",
    "--actor-num-nodes", "--actor-num-gpus-per-node", "--num-gpus-per-node",
    "--rollout-num-gpus", "--rollout-num-gpus-per-engine", "--colocate",
    "--tensor-model-parallel-size", "--pipeline-model-parallel-size",
    "--context-parallel-size", "--expert-model-parallel-size", "--expert-tensor-parallel-size",
    "--sglang-router-ip", "--sglang-router-port", "--sglang-engine-port-base",
    "--sglang-pp-size", "--sglang-dp-size", "--sglang-enable-dp-attention",
    "--sglang-config", "--rollout-external-engine-addrs", "--train-backend",
    "--megatron-config-path", "--critic-megatron-config-path",
    "--debug-rollout-only", "--debug-train-only", "--load-debug-rollout-data",
    "--tokenizer-model", "--tokenizer-type", "--global-batch-size", "--num-steps-per-rollout", "--num-rollout",
    "--hf-checkpoint", "--ref-load", "--load", "--save", "--save-hf", "--prompt-data",
}


class TrainingMode(str, enum.Enum):
    CENTRAL_ONLY = "central-only"
    SHARED_ALL_AGENTS = "shared-all-agents"


class Experiment(str, enum.Enum):
    CENTRAL_BASELINE = "A"
    ALL_AGENTS = "B"
    CAPABILITY_DECOUPLED = "C"
    BENCHMARK = "BENCHMARK"
    ALL_AGENTS_BASELINE = "D"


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
    finetune_method: str = "full"
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_type: str = "canonical"
    lora_target_modules: list[str] | None = None
    lora_dropout: float = 0.0
    lora_sync: str = "merged"
    lora_export_hf: bool = False
    kl_coefficient: float = 0.0
    clip_epsilon: float = 0.2
    optimizer: str = "adam"
    save_interval: int = 20
    export_hf_checkpoint: bool = True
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
    # Optional separate serving limit for frozen benchmark models.
    frozen_max_context_tokens: int | None = None
    max_response_tokens: int = 1024
    episode_timeout_seconds: int = 900
    max_iterations: int = 20
    report_recovery_max_attempts: int = 3
    delegate_recovery_max_attempts: int = 3
    capped_delegate_recovery_max_attempts: int = 2
    prefetch_public_sources: bool = False
    # Trusted host selection for recognized inline, file-only benchmark tasks.
    # None preserves each public contract's original Researcher/Reporter role.
    public_file_auditor: str | None = None
    max_parallel_delegates: int = 1
    subagent_max_turns: int = 20
    subagent_timeout_seconds: int = 600
    adapter_host: str = "127.0.0.1"
    # Zero asks the rollout worker to bind an ephemeral local port. This is the
    # safe default when several colocated rollout workers share one host.
    adapter_port: int = 0
    actor_request_concurrency: int = 0
    isolate_benchmark_episodes: bool = False
    sglang_router_host: str = "127.0.0.1"
    sglang_router_port: int = 30000
    # Independent RolloutManagers on one node must use disjoint 1024-port
    # engine blocks. The router has its own separately configured port.
    sglang_engine_port_base: int = 15000
    ray_address: str = "auto"
    cluster_preflight: bool = False
    preflight_timeout_seconds: int = 120
    actor_node_ips: list[str] = dataclasses.field(default_factory=list)
    rollout_node_ips: list[str] = dataclasses.field(default_factory=list)
    rollout_num_nodes: int | None = None
    rollout_gpus_per_node: int | None = None
    rollout_tensor_parallel_size: int | None = None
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
        if self.public_file_auditor is not None:
            if self.public_file_auditor != "coder":
                raise ValueError("public_file_auditor must be None or coder")
            if self.experiment is not Experiment.BENCHMARK:
                raise ValueError("public_file_auditor requires experiment BENCHMARK")
        if self.advantage_protocol not in {"scalar-zscore-v1", "classification-components-v1", "classification-components-v2"}:
            raise ValueError("unsupported advantage protocol")
        if self.question_sampling not in {"random", "coverage-stratified-v1", "coverage-stratified-v2"}:
            raise ValueError("unsupported question sampling protocol")
        if self.frozen_max_context_tokens is not None:
            if self.experiment is not Experiment.BENCHMARK:
                raise ValueError("frozen_max_context_tokens requires the native benchmark graph")
            if type(self.frozen_max_context_tokens) is not int or self.frozen_max_context_tokens <= self.max_response_tokens:
                raise ValueError("frozen_max_context_tokens must exceed max_response_tokens")
        if self.frozen_syntax_grammar_backend not in (None, "sglang"):
            raise ValueError("frozen_syntax_grammar_backend must be None or sglang")
        if not self.run_id:
            raise ValueError("run_id must not be empty")
        if self.train_steps < 1:
            raise ValueError("train_steps must be positive")
        if not isinstance(self.export_hf_checkpoint, bool):
            raise ValueError("export_hf_checkpoint must be a boolean")
        if self.checkpoint_save_mode not in {"full", "weights_only"}:
            raise ValueError("checkpoint_save_mode must be full or weights_only")
        if any(arg.split("=", 1)[0] == "--checkpoint-save-mode" for arg in self.extra_slime_args):
            raise ValueError("set checkpoint_save_mode through the training config or --checkpoint-save-mode")
        if self.checkpoint_save_mode == "weights_only":
            if self.bridge_lora:
                raise ValueError("Bridge LoRA needs a compact resume checkpoint; select --checkpoint-save-mode full")
            if not self.export_hf_checkpoint:
                raise ValueError("weights_only requires export_hf_checkpoint=true")
            if self.resume_from:
                raise ValueError("weights_only does not support resume_from; select full to resume optimizer state")
            incompatible = {"--release-train", "--use-critic", "--save", "--save-hf", "--no-save-optim"}
            if any(arg.split("=", 1)[0] in incompatible for arg in self.extra_slime_args):
                raise ValueError("weights_only owns save paths and cannot use release-train, critic or optimizer-save overrides")
        if self.finetune_method not in ("full", "lora"):
            raise ValueError("finetune_method must be full or lora")
        from slime_plugins.peft.config import validate_options

        validate_options(self.lora_type, self.lora_target_modules, self.lora_rank, self.lora_alpha,
                         self.lora_dropout, self.lora_sync)
        if type(self.lora_export_hf) is not bool:
            raise ValueError("lora_export_hf must be boolean")
        if self.finetune_method == "lora":
            if self.lora_export_hf and not self.export_hf_checkpoint:
                raise ValueError("lora_export_hf requires export_hf_checkpoint=true")
            if self.lora_sync == "adapter" and (
                self.fully_async or self.effective_rollout_tp != 1 or self.effective_rollout_nodes != 1
                or self.num_nodes != 1 or self.custom_generate_function != "slime_plugins.stackplanner.generate.generate"
            ):
                raise ValueError("Adapter sync requires single-node synchronous SP and rollout TP=1")
            if self.capability_decoupling or self.algorithm == "ppo":
                raise ValueError("LoRA requires a group-relative actor without capability decoupling (A, D or BENCHMARK)")
            if (self.tensor_parallel_size, self.pipeline_parallel_size, self.expert_parallel_size) != (1, 1, 1):
                raise ValueError("LoRA requires actor TP=PP=EP=1; use data parallelism for multiple GPUs")
            if self.rollout_only:
                raise ValueError("For rollout-only inference use the merged HF weights without LoRA training")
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
        for name in (
            "num_nodes", "gpus_per_node", "tensor_parallel_size", "pipeline_parallel_size",
            "context_parallel_size", "data_parallel_size", "expert_parallel_size",
            "preflight_timeout_seconds", "rollout_num_nodes", "rollout_gpus_per_node",
            "rollout_tensor_parallel_size",
        ):
            value = getattr(self, name)
            if value is None and name.startswith("rollout_"):
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.rollout_num_gpus is not None:
            if type(self.rollout_num_gpus) is not int or self.rollout_num_gpus < 1:
                raise ValueError("rollout_num_gpus must be a positive integer")
            if self.rollout_num_gpus % self.effective_rollout_tp:
                raise ValueError("rollout_num_gpus must be divisible by rollout tensor parallel size")
            if ((self.rollout_num_nodes is not None or self.rollout_gpus_per_node is not None)
                    and self.rollout_num_gpus != self.effective_rollout_nodes * self.effective_rollout_gpus_per_node):
                raise ValueError("rollout_num_gpus conflicts with rollout_num_nodes * rollout_gpus_per_node")
        if not isinstance(self.ray_address, str) or not self.ray_address.strip() or self.ray_address in {"local", "None"}:
            raise ValueError("ray_address must identify an existing cluster (auto or host:port)")
        if not isinstance(self.cluster_preflight, bool):
            raise ValueError("cluster_preflight must be a boolean")
        for name in ("colocate", "fully_async", "offload"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        for name, count in (("actor_node_ips", self.num_nodes), ("rollout_node_ips", self.effective_rollout_nodes)):
            nodes = getattr(self, name)
            if not isinstance(nodes, list) or any(not isinstance(node, str) or not node.strip() for node in nodes):
                raise ValueError(f"{name} must be a list of node IPs or hostnames")
            if nodes and (len(nodes) != count or len(set(nodes)) != count):
                raise ValueError(f"{name} must contain exactly {count} distinct nodes")
        if self.colocate and (
            self.effective_rollout_num_gpus != self.num_nodes * self.gpus_per_node
            or self.effective_rollout_nodes != self.num_nodes
            or self.effective_rollout_gpus_per_node != self.gpus_per_node
            or (self.rollout_node_ips and self.rollout_node_ips != self.actor_node_ips)
        ):
            raise ValueError("colocate requires identical actor and rollout nodes and GPU counts")
        if self.fully_async and self.colocate and not self.train_only:
            raise ValueError("asynchronous training requires separate GPUs; set colocate=false or --no-fully-async")
        options = [arg.split("=", 1)[0].replace("_", "-") for arg in self.extra_slime_args if arg.startswith("--")]
        managed = self._managed_slime_options
        if any(name.startswith(option) for option in options for name in managed):
            raise ValueError("extra_slime_args cannot override managed topology, placement, router, model/data/output paths, tokenizer, or batch options")
        engine_port_limit = self.sglang_engine_port_base + 1024
        if self.sglang_engine_port_base < 1024 or engine_port_limit > 65536:
            raise ValueError("sglang_engine_port_base must reserve a complete 1024-port block within 1024..65535")
        if self.sglang_engine_port_base <= self.sglang_router_port < engine_port_limit:
            raise ValueError("sglang_router_port must not overlap this run's reserved SGLang engine-port block")
        if type(self.actor_request_concurrency) is not int or self.actor_request_concurrency < 0:
            raise ValueError("actor_request_concurrency must be a nonnegative integer")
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
        if not isinstance(self.isolate_benchmark_episodes, bool):
            raise ValueError("isolate_benchmark_episodes must be a boolean")
        if self.isolate_benchmark_episodes and (self.experiment != Experiment.BENCHMARK or self.adapter_port != 0):
            raise ValueError("isolated episodes require BENCHMARK and an ephemeral adapter port")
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
        if (self.custom_generate_function.replace(":", ".") in {
                "slime_plugins.stackplanner.generate.generate",
                "slime_plugins.stackplanner.benchmark_training.generate",
            }
                and not self.train_only and self.top_p != 1.0):
            raise ValueError(
                "The built-in StackPlanner rollout currently requires top_p=1.0; "
                "it does not preserve the exact nucleus token metadata needed for training. "
                "A custom_generate_function may implement its own top-p replay support."
            )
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
            Experiment.ALL_AGENTS_BASELINE: (
                TrainingMode.SHARED_ALL_AGENTS,
                False,
                DecouplingScope.NONE,
            ),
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

    @property
    def bridge_lora(self) -> bool:
        return self.finetune_method == "lora" and self.lora_type != "legacy"

    @property
    def _managed_slime_options(self) -> set[str]:
        if self.finetune_method == "lora":
            return _MANAGED_SLIME_OPTIONS | {"--finetune"}
        return _MANAGED_SLIME_OPTIONS

    @property
    def protected_custom_config_keys(self) -> set[str]:
        """Use the same owned options for CLI and custom YAML overrides."""
        keys = {option[2:].replace("-", "_") for option in self._managed_slime_options}
        keys.update(("data_parallel_size", "start_rollout_id"))
        if self.resume_from:
            keys.update(("ckpt_step", "non_persistent_ckpt_type"))
        if self.ole_enabled:
            keys.update(("rollout_function_path", "rollout_data_postprocess_path", "data_source_path", "rollout_global_dataset"))
        return keys

    def as_dict(self) -> dict[str, Any]:
        raw = dataclasses.asdict(self)
        raw["mode"] = self.mode.value
        raw["experiment"] = self.experiment.value
        raw["decoupling_scope"] = self.decoupling_scope.value
        return raw

    @property
    def effective_rollout_nodes(self) -> int:
        if self.rollout_num_nodes is not None:
            return self.rollout_num_nodes
        if not self.colocate and self.rollout_num_gpus is not None:
            per_node = self.rollout_gpus_per_node or self.gpus_per_node
            return (self.rollout_num_gpus + per_node - 1) // per_node
        return self.num_nodes if self.rollout_gpus_per_node is None or self.colocate else 1

    @property
    def effective_rollout_gpus_per_node(self) -> int:
        if self.rollout_gpus_per_node is not None:
            return self.rollout_gpus_per_node
        if self.rollout_num_gpus is not None and self.rollout_num_nodes is not None:
            if self.rollout_num_gpus % self.effective_rollout_nodes:
                raise ValueError("rollout_num_gpus conflicts with equal rollout_num_nodes allocation")
            return self.rollout_num_gpus // self.effective_rollout_nodes
        return self.gpus_per_node

    @property
    def effective_rollout_num_gpus(self) -> int:
        if self.rollout_num_gpus is not None:
            return self.rollout_num_gpus
        return self.effective_rollout_nodes * self.effective_rollout_gpus_per_node

    @property
    def effective_rollout_tp(self) -> int:
        return self.rollout_tensor_parallel_size if self.rollout_tensor_parallel_size is not None else self.tensor_parallel_size

    @property
    def run_dir(self) -> Path:
        if not self.run_id:
            raise ValueError("run_id is required before resolving run_dir")
        root = Path(self.output_root).expanduser()
        if not root.is_absolute():
            root = _REPOSITORY_ROOT / root
        return root.resolve() / self.run_id
