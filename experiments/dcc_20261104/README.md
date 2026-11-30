# Qwen3-30B-A3B Central-only LoRA

Approved 2026-11-04. Each dataset receives 50 optimizer updates, with 8 questions
and 8 independent trajectories per question in each update. Frozen specialist
responses are excluded from the training loss. Final evaluation uses 21 fixed
held-out questions per dataset, paired with the original base model.

The subsequent full-test evaluation request supersedes that 21-question scope.
It evaluates existing adapters without further training; the default CLI still
requires the original fixed selection unless `selection_mode: "full-test"` is
explicitly supplied.

The requested model and training settings are recorded in `plan.json`.
Machine-specific configuration is supplied through an untracked runtime JSON file.
Rewards, checkpoints, recovery state, logs and evaluation results belong under the
configured persistent `output_root`; large artifacts and credentials never enter Git.

`train_lora.py` runs under `torchrun` and requires `--config` and `--server`.
Use `--local-root` for local model-publication/sandbox staging, and `--serving-node`
when inference runs on another SSH host. `launch_services.py --config` accepts an
untracked JSON service configuration with `python`, `model_path`, `artifact_root`,
and `services` (each with `label`, `port`, `devices`, and `lora`).
Optional `no_proxy` entries augment the existing environment.

The runner logs rewards, group advantages, loss, policy KL, gradient norm, LoRA
parameter changes, token lengths and elapsed time. All specialist and auxiliary
model calls remain frozen. Checkpoints contain LoRA parameters and optimizer
recovery state; frozen base weights are never exported with adapters.

Acceptance requirements before long runs:

- Real generation and forward/backward beyond 64K, with matching YaRN settings.
- Trainable parameters consist only of the requested LoRA matrices.
- Rollout tokens and log probabilities come from the serving engine.
- Adapter publication, reload and optimizer recovery work.
- Native benchmark graph, public/private input separation and fixed scoring remain intact.

Use experiment-owned processes and explicit PID records; do not interfere with
unrelated workloads sharing the host.

The vendored native harness is synchronized with upstream `DCCv2` at `0eb7951`.
Specialist context compaction preserves its system contract, and native delivery
validation rejects unparsed Qwen control tokens. Labels and scoring are unchanged.

`supervise.py --config` accepts private commands and SSH ownership records, tracks
completion/recovery state, and restarts failed owned jobs up to a bounded limit.
Rounds with no within-question reward variance are saved and resampled without
counting an optimizer update; eight consecutive such rounds stop for diagnosis.
CPU coordination uses Gloo during remote rollouts, while GPU gradient reduction
uses NCCL. Optional private `live_log` paths stage stdout locally; supervision
copies closed snapshots to persistent storage at every health check.
The restart budget counts consecutive failures without a new training update;
a persisted update resets that budget while preserving the total restart count.
Completed jobs are not repeatedly probed or recopied. Infrastructure failures
retain exception types, source basenames and line numbers for diagnosis, without
recording exception messages, absolute paths or model/tool content.
`audit.py --config <private-supervisor-config> --output <persistent-audit-dir>`
records an additional health audit every 1,800 seconds. It flags stopped jobs,
stale progress, nonfinite metrics, all-zero rewards and incomplete evaluation
coverage. It does not wake an AI agent or automatically rewrite failed results.
`evaluate.py` uses fixed held-out selections and routes
adapters only to CentralAgent; failed/invalid deliveries retain their status and
coverage in the native diagnostic subset report.

Evaluation has independent sampling settings in the runtime training config:

```json
{
  "eval_temperature": 0.6,
  "eval_top_p": 0.95,
  "eval_top_k": 20,
  "eval_min_p": 0.0,
  "seed": 42
}
```

These are the [Qwen3-30B-A3B thinking recommendations](https://huggingface.co/Qwen/Qwen3-30B-A3B#best-practices);
the model card warns that greedy decoding can produce endless repetition.
Apply the same sampling protocol to both paired arms and all model roles.
The legacy defaults remain temperature 0.0 / top_p 1.0; optional top_k/min_p
default to null and are omitted from requests (`top_k=-1` disables that filter).
The configured seed is sent to evaluation model calls, with the actor adapter
mapping OpenAI `seed` to SGLang `sampling_seed`. Training temperature/top_p and
training requests remain unchanged. The inference manifest records actual
temperature, top_p, top_k, min_p and seed; full-evaluation aggregation checks
these across shards and arms. Old manifests without the new fields retain
legacy defaults. Use a new versioned output when changing this protocol.

Control traces include bounded delegate completion/recovery and verification
status, without memory bodies, evidence text or model reasoning.
`stage_evaluation.py --config <private-json>` runs a command whose output is in
`local_output`, copying snapshots to `persistent_output` every 120 seconds.
Snapshots are sequential `evaluation-snapshot.tar` objects containing all saved
episode diagnostics. Final reports, manifests and predictions are also exported
as ordinary files. This keeps shared-storage metadata operations out of inference workers. A successful
final flush publishes the completion marker last; failed runs retain diagnostics
without publishing completion. Resume uses the same saved predictions and retry
budgets. All permanent results and logs remain in the configured save directory.

Official CLAUSE scoring requires its own Python environment with
`transformers==4.44.2`, `bert-score==0.3.13`, `nltk==3.8.1`, and
`rouge-score==0.1.2`. Pass it via `--scoring-python`; the native scoring protocol
and all official metrics remain unchanged. Qwen3 inference keeps its newer
Transformers version.
The scorer appends the calling environment's packages only as a fallback for
native harness dependencies and verifies its own Transformers version first.

The training-only MoE dispatch uses one expert-count transfer per layer in place
of per-expert CUDA synchronization. Optional `--moe-expert-group-size`
groups similarly populated experts into batched matrix products; the default
of 1 retains sequential expert projections. Grouped dispatch adds temporary
memory and requires renewed long-context acceptance before enabling it in a run.
Inputs above 16,384 tokens retain sequential dispatch to preserve its accepted
long-context memory bound.
Native router weights and expert networks are unchanged; regression checks
compare both outputs and gradients. Terminal
EOS tokens stay in training trajectories and are omitted from wire messages.
RAG-backed inputs require an explicit local `DCC_CONFIG` and credentials before
model loading, so a missing retrieval setup cannot silently become task reward.
`clause_training_guidance.json` supplies training-only delegation guidance for
the native reporter, its CLAUSE skill, and verified JSON artifact delivery.
It contains no task answers; default paired evaluation omits training guidance.
An explicitly versioned repair protocol may pass the public training execution
prefix with `--execution-guidance`, identically to base and LoRA. Preserve the
original protocol's results and record the changed guidance in the new manifest.

Inference service configuration can set `tensor_parallel_size`,
`mem_fraction_static`, `max_total_tokens`, and `max_running_requests` per service.
`disable_cuda_graph` and `disable_overlap_schedule` provide conservative serving
settings for investigating engine failures without changing model sampling.
For SGLang 0.5.5.post3, set `replicated_kv_lora_fix` when TP exceeds the KV-head
count. The version-checked backport sizes QKV LoRA-B buffers from the live local
projection and slices V after the original, unreplicated K rows. Regression
checks cover all ranks at TP 1/2/4/8/16. Existing serving processes must restart
to load the fix; adapters from affected TP layouts require a validity audit.
Colocated layouts must pass the real long-context backward acceptance while the
inference cache is resident. Frozen calls omit adapter routing even when they
share the serving engine with Central. Recovery preserves the question-sampling
RNG state, including rounds resampled for zero variance.

Central malformed/empty responses are policy failures with zero reward; service
failures retain infrastructure status and bounded retries. Retrying one episode
does not block collection of other completed episodes. KL diagnostics use the
old-policy-weighted K3 direction and float64 accumulation; they are detached from
the GRPO objective.
The Qwen judge callback defaults to disabled thinking and the caller's original
token cap. A versioned custom-judge repair may explicitly set `thinking: enabled`
and `max_tokens` together after synthetic A/E/C/S calibration. Reuse the saved
SP predictions, keep the official judging prompt unchanged, and record these
settings in scoring provenance; never regenerate answers during judge repair.

Evaluation retries only infrastructure failures, at most twice per fixed question.
Policy failures retain their original result. Every attempt is audited separately;
the canonical predictions retain exactly one row per question and preserve the
retry budget across restarts. Completed evaluation markers must be explicitly
archived before reopening an older run for infrastructure recovery.

Trainer restarts reclaim stale adapters only when both the run-name prefix and
the exact publication directory match their own namespace. Between rounds,
the drained previous adapter is unloaded before its replacement is loaded,
so publication also works when the engine's adapter slots are full.

The staging wrapper also accepts `completion_marker`, `archive_name` and
`final_files` for owned training continuations. Point the private training
configuration at a local staging root and persist snapshots to the approved save
root. `resume_local_recovery` resumes the highest complete local optimizer/RNG
checkpoint, including one newer than the last shared-storage export. Recovery
checkpoints remain in the packed archive; selected final adapter files, metrics
and status are exported separately. The durable training completion marker is
published only after the final archive and selected files have been flushed.

For an owned, already prepared local directory, `local_is_authoritative` starts
compute before probing shared completion metadata. Existing local predictions and
checkpoint state retain their original retry/resume semantics; if the directory
is missing, durable archive recovery still runs before compute. Persistence and
its completion marker continue to follow the final successful flush.
Supervised staged jobs can set `local_probe_output` to their owned local output
and `logs_in_staged_output: true` when the live log is included in staged
snapshots. Probes then use local progress and defer shared completion checks
until a local completion marker exists. A job is complete only after both local
and durable completion markers exist.

`summarize_evaluations.py --config <private-json> --output <result-dir>` combines
paired native reports into Markdown, JSON and a per-question CSV. Its `datasets`
mapping gives each dataset's `kind` (`nba`, `finauditing`, or `clause`), `base`
and `final` result directories. It checks all 21 unique held-out IDs, recorded
public-input fingerprints, matching generation settings and source revisions,
and the final adapter's 50 updates. It keeps failed deliveries in NBA's selected
question denominator and labels CLAUSE metrics' conditional denominators.
Paths, generated reports and all per-question results remain outside Git.

Full-test selections must contain every test ID, exactly once. `evaluate.py`
supports disjoint deterministic partitions through `--shard-count` and
`--shard-index`; keep the same immutable source revision and generation settings
across paired arms and shards. `summarize_full_evaluation.py` requires completion
markers, verifies full coverage, input fingerprints, pinned source revisions and
the complete set of shard indices, and aggregates cached
native scores without regenerating or judging answers. It reports NBA source
complexities 0/1/2 as Level 1/2/3, and discloses previously trained versus unseen
IDs separately. NBA and FinAuditing training partitions were drawn from their
original releases; full-release scores therefore include training overlap.

`prefetch_public_sources` enables native read-only evidence preparation with a
local tokenizer and reserved output/context budget. Only complete source content
actually exposed to the specialist model counts toward the native source gate.
Host execution, truncated previews and model claims do not establish coverage.
Recovery resumes genuinely unread ranges instead of restarting long documents.
The full report retains failed questions in accuracy denominators and separately
lists completion, empty text, empty JSON arrays and native failure statuses.

Train-only delivery diagnostics can opt into `record_subagent_candidates` and
`record_finish_control` to retain ordinary final candidates, public schema gaps,
FINISH arguments and native rejection reasons. These records exclude provider
reasoning fields and tool-result bodies; they are runtime artifacts, not source
files to commit.

CLAUSE selections may keep `source` pointed at the public inference manifest
and set `scoring_source` to the corresponding private task manifest. Before any
model work, evaluation verifies the selected IDs, splits, benchmark and public
input fingerprints against that private source. Generation jobs retain the
original public tasks; only the offline scorer receives the bound annotations.
Missing CLAUSE annotations fail before generation. NBA and FinAuditing retain
their native bundle label binding.


`evaluate.py --diagnose-delivery` enables optional delivery observation for a
normal held-out evaluation or a transparently selected failed execution. It does
not change task selection, model requests, native gates, sampling or retry policy.
Each attempt writes `delivery-diagnostics/task-<id>/attempt-<n>/tool-audit.jsonl`
inside the evaluation output. Records include bounded ordinary public final
candidates (at most 65,536 characters), up to 12 bounded native evidence gaps,
completion/stop metadata and structural token usage. Post-delegation events show
the actual native acceptance result. Provider reasoning, request prompts, tool
bodies and credential fields are excluded; recognizable credential strings are
redacted only in the diagnostic copy. Hooks are restored on completion or failure
so a process-pool worker can safely serve its next task. The shared public-candidate
observer is also used by `diagnose_delivery.py`; that CLI retains its training-only,
no-gold guard. This flag itself neither selects failed tasks nor authorizes retries.

`--diagnose-http` additionally enables passive HTTP observations in each isolated
worker episode, under that attempt's `wire/` directory. It records actual public
messages, tool results, response format and public response content; HTTP
headers, credential fields and provider-private reasoning are omitted. These
larger private files belong with experiment logs on the save volume and must
never be committed. The flag is recorded in the manifest but, like delivery
observation, does not alter model inputs or permit resampling saved failures.
Hooks are removed before a worker serves its next episode, including on failure.
