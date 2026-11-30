# CLAUSE-only repair

Native Central prompt rendering now aligns the exact trusted legacy CLAUSE
file/envelope control block with its existing public raw-array transport.
It authenticates the visible original task suffix against the strict bound
CLAUSE contract, works on a detached model-message copy, and preserves the
immutable task, source, state, budgets and original model response. Custom
wording, other tasks and source/history messages remain unchanged. The public
Skill also describes all five issue families without requiring a second
incompatible statement for every finding. These execution fixes require new
frozen evaluations; they do not establish an improved model score by themselves.

The bounded native quote feedback now explicitly separates verbatim source
evidence in `text` from the model's analysis in `explanation`. After repeated
mismatches, the model must independently recheck the source and correct its
evidence or revise an unsupported claim. Contract defects and candidate quote
mismatches alone are distinct from unavailable required source. Actual unmet
requirements still retain partial/blocked status. This guidance adds no model
calls, changes no candidate bytes, and provides no replacement passages or
private labels. It needs new paired inference to establish any quality benefit.

An optional private `rollout_quality_limits` training configuration can stop
before an optimizer update when any dataset falls below
`minimum_completion_rate` or `minimum_active_question_group_rate`, or exceeds
`maximum_empty_prediction_rate`. The complete 8 x 8 batch is saved first.
Completed CLAUSE episodes must expose their empty-answer diagnostic when that
limit is used. A failed gate enters `needs_diagnosis`, including when the batch
was prefetched, and never requests a replacement batch to pass the gate. The
default is disabled, preserving existing experiments. This is a training
execution safeguard; passing it does not establish a held-out score gain.
The common plugin configuration schema carries this field through worker
loading and serialization. The native DCC trainer validates that schema before
GPU allocation; the generic slime optimizer does not implement this stop gate.

`python -m experiments.dcc_clause_repair_20261119.cohort_diagnostic "$RUN" --output "$REPORT"`
produces a separate, read-only full-cohort diagnosis, including completion,
matched-document coverage, conditional ROUGE-L and all-question quality, split
by source/category. Every fixed question remains in the denominator; native
inference failures and no matches contribute zero to all-question quality.
Missing/duplicate records, inconsistent scored answers and unresolved scorer
errors are rejected. This command never selects a checkpoint, changes native
scores or replaces failed predictions. The existing `diagnose.py` learning
curve exporter is independent and retains its original interface.

This experiment isolates CLAUSE from the mixed policy. It starts a fresh
Central-only LoRA and optimizer from the original base model, rather than
resuming the mixed adapter. Specialists remain frozen.

The objective is the existing native alignment-F1 times matched-group ROUGE-L.
Unlike conditional ROUGE-L alone, it penalizes unmatched extra findings and
missed defects. `rewards.py` adds public source quotation and duplicate-finding
diagnostics without changing that scalar or rewriting the model's answer.
Strict contiguous quotation rates are diagnostics: two valid source sentences
quoted from different places need not form a contiguous source substring.

`workflow.txt` asks the reporter to finish the complete document audit, then
verify the verbatim evidence and the other relevant statement in that same
document. Training and paired evaluation use the identical public workflow.
Optional native `SP_CLAUSE_QUOTE_REVIEW=1` enables bounded model feedback;
the host must never choose findings, substitute source passages, or use labels
to repair predictions. Record the flag in evaluation provenance.

`prepare.py` reuses existing fixed 21-question validation and test selections,
excludes their IDs, document families and exact document contents from training,
and removes all other datasets. Prepared configuration/data is immutable and
must stay outside Git. Existing historical question lists have already been
used for diagnosis; reruns are fixed-set comparisons, not a fresh blind test.

Default settings: 50 isolated updates, 8 prompts times 8 trajectories, LR 1e-6,
asynchronous one-batch prefetch, 73,728-token context, and the same 16,384-token
per-call response budget in training and evaluation. `--max-response-tokens`
changes both together. The common trainer retains
rank-16 / alpha-32 Central-only LoRA. Validation checkpoints are 5/10/20/40/50.

```bash
python experiments/dcc_clause_repair_20261119/prepare.py \
  --source-config "$SOURCE_CONFIG" --source-rows "$SOURCE_ROWS" \
  --validation-selection "$VALIDATION_SELECTION" --test-selection "$TEST_SELECTION" \
  --repo-root "$REPO_ROOT" --output "$LOCAL_ROOT/prepared" \
  --save-root "$SAVE_ROOT" --server "$ACTOR_SERVER" \
  --scoring-python "$CLAUSE_SCORING_PYTHON"
```

The generated `commands.json` contains command arrays for baseline evaluation,
staged training and checkpoint evaluation. It does not launch anything. All
commands must inherit `quote_review_environment` consistently if native quote
review is being tested. The staged training launcher also applies that mapping
explicitly. `--semantic-review` opts in to native reporter review; otherwise
the generated mapping explicitly disables it, overriding inherited shell state.
Allocate training and inference GPUs separately after
checking for unrelated workloads. Use `--serving-node` when needed.
When validation overlaps training, use `--evaluation-server "$EVALUATION_SERVER"`
and, for a remote replica, `--evaluation-serving-node "$EVALUATION_NODE"`.
This binds both Central and frozen specialists to the dedicated evaluation
replica and stages evaluation adapters to its host. The generated training
endpoint is unchanged. With no override, evaluation retains the original shared
endpoint behavior. A dedicated local evaluation replica does not inherit the
remote training staging host.

Changing only `evaluate.py --server` routes Central; frozen specialists still
read `frozen_base_url` from the configuration. For multiple concurrent evaluation
arms, prepare a matching evaluation configuration per replica. Otherwise the
Reporters can all queue on one engine even when the Central calls are distributed.
Do not silently edit or pool completed outputs after changing serving placement.
The fleet trainer now keeps each episode's frozen specialists on its assigned
rollout replica as well. Only Central receives the published LoRA adapter;
the episode override does not mutate dataset configuration or redirect a
separately configured endpoint in other training entry points.

`--syntax-grammar-backend sglang` explicitly enables the native final-turn
grammar in both generated training and evaluation commands. The resolved
`frozen_syntax_grammar_backend` capability is independent of the native opt-in
flag and defaults to no declaration. Merely declaring the capability does not
enable grammar. Both the generic and benchmark training builders propagate it;
evaluation records the effective CLI/config capability in its manifest.
This option is experimental until real-service delivery and quality checks pass.

`SP_CLAUSE_CAPPED_REPETITION_FEEDBACK=1` is a separate, default-off native
recovery intervention. Its effective CLAUSE flag is recorded in the evaluation
manifest and paired provenance. A previously absent flag means disabled;
enabling it requires fresh outputs and cannot relabel a saved evaluation.
It does not activate in already frozen source snapshots. Native implementation
and real-data quality validation must be completed before claiming a repair.
`prepare.py --capped-repetition-feedback` applies the same flag to training and
evaluation recovery; omission explicitly disables it in the generated runtime
mapping rather than inheriting an unrecorded shell value.

For a separate, isolated CLAUSE diagnosis, `http_audit.observe_http(directory)`
temporarily observes the existing loop-local HTTP clients. Enter before calling
inference and leave only after native children drain. It sends no requests and
records whitelisted JSON request fields, public messages/tool results, effective
response format, response content and finish reason. HTTP headers/credentials
and private reasoning fields are omitted; streaming bodies are not consumed.
Use a fresh private runtime directory and archive it with the experiment.
This process-local observer is never enabled in an existing evaluation by import.

`python -m experiments.dcc_clause_repair_20261119.wire_diagnostic --help`
provides a separate, single-worker native episode for a named CLAUSE member of
the existing held-out selection. It binds Central and frozen specialists to the
same replica, retains delivery diagnostics, records the effective configuration
before inference, strips private gold from the generation job, and unloads its
own adapter on exit. Use a fresh private output directory and stage it to the
experiment save volume. This diagnostic never replaces an original prediction
and reports no benchmark score; its serial scheduling differs from a parallel
evaluation even when model and sampling settings match.

Staged training writes locally and incrementally persists to the provided save
root. Evaluation destinations must also be on the experiment save volume.
Fresh preparation rejects an already existing local compute run and creates an
empty authoritative local directory. Its first startup avoids resolving the
shared-storage path before GPU work. After local storage loss, the staging
wrapper restores persistent increments using its ordinary recovery path.

Use the same 21 validation tasks, inference settings and native scoring for all
checkpoint candidates. `selection.py` rejects incomplete or incompatible runs
and protects matched-document coverage, alignment F1, and all-question ROUGE-L
with no matches counted as zero, plus native matched-document ROUGE-L. Among checkpoints that pass, it prefers mean
alignment-F1 times ROUGE-L, which must strictly improve over baseline. If none pass, it returns no checkpoint; it must not
declare the least-bad model an improvement. Only after selection run the fixed
test once, with the same workflow in the raw and trained arms.

Learning-rate changes, corrected rewards, workflow changes and native feedback
are separate interventions. A changed workflow can improve a raw model without
establishing an RL gain. Keep native scoring, old outputs and all historical
metrics unchanged. Preparation and CPU tests establish no new model score.

`review.py --config "$PRIVATE_REVIEW_CONFIG"` resumes incomplete checkpoint
evaluations and runs the paired fixed test only after validation selection.
Its private JSON supplies `baseline`, `review_root`, `evaluation_root`,
`persistent_evaluation_root`, `stage_script`, `checkpoint_roots`, candidate
`steps`, and `validation_commands` (argument arrays with `{output}` and
`{adapter}` placeholders). Optional `cwd`, `environment`, `snapshot_seconds`
and `test_commands` (`raw`/`trained` arrays) control execution. These runtime
files, endpoints, logs and checkpoints stay outside Git.

Supply the local compute recovery directory before the persistent recovery
directory in `checkpoint_roots`. Only a checkpoint with adapter weights,
adapter configuration and a matching publication record is usable. This
avoids starting inference against a not-yet-materialized shared-storage path.
Independent failed/missing candidates are reported and do not block other
validation runs. Completed validation outputs are reused; incomplete native
inference can resume through the common evaluator. All new runs are staged to
persistent storage, including their native score rows.

For a predeclared sampler comparison, `review_completed_arms` in `review.py`
accepts candidate dictionaries with `arm`, `step`, `adapter` and `run_directory`.
It waits for every declared evaluation to finish, binds each saved adapter,
and excludes completed failed candidates independently without resampling.
Identical update numbers in different arms remain distinct candidates. An
incomplete raw baseline still prevents all selection. Run any selected test
only after this comparison, never select another arm from test failures.

Do not treat the last training step as the release model. The observed
fixed-validation trend can peak early: protected coverage, alignment and
all-question scores must all pass before a checkpoint replaces the raw arm.
Conditional matched-document ROUGE-L may rise while matched-document coverage
falls. Keep both denominators visible. New harness/workflow changes need a new
paired baseline; never compare checkpoints across those changes.

An elapsed host episode budget now retains available actor trajectories with
zero reward and `episode_deadline_exhausted` termination, rather than deleting
and resampling the failed answer as infrastructure. Provider/RPC timeouts remain
infrastructure failures. Evaluation likewise keeps budget exhaustion in the
original denominator without retrying it. Manifests bind that policy, the
episode time limit and infrastructure retry budget; resuming cannot overwrite
saved predictions' protocol. Existing frozen experiments retain their original
behavior and must not be pooled with this new protocol. Checkpoint gates also
reject increases in empty arrays even when aggregate quality improves.

`diagnose.py --baseline "$BASELINE" --candidate "5=$STEP5" \
--metrics "$METRICS" --output "$OUTPUT"` exports PNG/PDF curves and CSV data.
Repeat `--candidate` for each completed checkpoint. It checks matching
validation provenance, plots matched-document and all-question scores together,
and exports only allowlisted aggregate training fields. Missing training steps
are neither reconstructed nor silently interpolated.

`scope_guidance.txt` is an optional, unproven workflow experiment: align actors,
objects, time, conditions, exceptions and precedence before declaring a conflict.
It also distinguishes document-supported ambiguity/omission/structural defects
from desirable safeguards. Append it to a frozen copy of `workflow.txt`; it is
not enabled by `prepare.py` and does not change native acceptance or scoring.

`workflow_trial.py --config "$PRIVATE_TRIAL_CONFIG"` evaluates that intervention
on the fixed validation set with the same published policy. Its JSON extends
the review runtime fields with `baseline`, `policy_step`, `reference_adapter`,
`candidate_name`, `checkpoint_roots` and one `command` array. The original arm's
adapter path and all provenance except public guidance must stay bound. It
reports improvement only after the same quality gates pass. This establishes
a workflow effect, not an RL gain; use matching raw/trained test arms to assess
RL separately. Do not select or rewrite findings on the host.
For an independent quote-feedback ablation, set `change_key` to
`clause_quote_review` and change only `SP_CLAUSE_QUOTE_REVIEW` in that run's
environment. Guidance and every other recorded protocol field must remain
unchanged. Never attribute a combined prompt/feedback change to either alone.

Use `change_key: "harness_revision"` for a native harness ablation. Bind both
source revisions explicitly and keep the public workflow, quote-review flag,
sampling settings, fixed questions and published policy unchanged. A source
quotation fix must produce new model answers through bounded public feedback;
it must never strip wrappers, replace evidence or rerank findings on the host.
Re-evaluate raw and trained policies under the same new harness before claiming
an RL improvement.

`literal_guidance.txt` is a separate, unproven validation intervention for the
initial reporter delegation. Append it to a frozen copy of `workflow.txt` and
change no native code in that trial. Record measured failure evidence and
denominators outside Git before claiming any final test improvement.

Native quotation telemetry now retains allowlisted per-index reasons and counts
`unmatched_outer_wrapper`, `unmatched_line_prefix`, and `not_verbatim_source`.
Only already-flagged indices are exported. These are counts of review events,
so a repeatedly flagged finding can contribute more than once. They record
no replacement text, document contents, model prose or private annotations,
and do not change the reward scalar or native scores.

`semantic_review_guidance.txt` retains the exploratory Central-level revision
workflow for diagnosis. The native completed-report guard permits only finish
after an accepted report, so that workflow cannot execute its requested second
delegation. Its partial trial was cancelled; use the independently opted-in
reporter review below for new experiments.

Training and evaluation now use the same `attach_public_guidance` helper.
Guidance is prefixed inside the existing current HumanMessage, preserving its
ID, metadata, original task content and the independent task contract. Native
SP records only the latest visible user turn as the authoritative request;
its explicit fresh-turn isolation can also remove earlier user messages. A
separate prelude is therefore not a reliable persistent workflow channel.
Evaluation records `guidance_delivery: latest-user-inline-v1`. Historical
results with separate preludes are normalized as `legacy-prelude-v1`; checkpoint
selection must require a newly paired raw baseline with the same delivery.
This changes the effective prompt and requires newly generated evaluations.

The optional native `SP_CLAUSE_SEMANTIC_REVIEW=1` is recorded independently
from quotation review. Content-free semantic events distinguish a requested
pass, a subsequent format-qualified model completion, missing public source,
and exhaustion. A completion event is not a correctness judgment. The scalar
reward and official scores are unchanged. Keep both flags and native revision
identical between raw and trained arms, and do not compare this intervention
with historical runs lacking its provenance.

When the training config uses lexical-only resources, pass `--evaluation-resource-root` to `prepare.py` with the complete pinned native CLAUSE resources. This keeps fast training rewards separate from full seven-metric evaluation. Evaluation now checks the required resource files before starting inference; native resource validation and scoring remain unchanged.


`--frozen-use-eval-sampling` is an optional training ablation. It makes frozen
specialists use the configured evaluation sampler during rollout, while the
trainable actor retains its exploration sampler. It defaults off, preserving
historical training. It does not change evaluation behavior, unfreeze specialist
weights or guarantee deterministic trajectories. Evaluation sampling may itself
be stochastic; this option does not imply greedy generation. Use a new frozen source and
run directory; record the flag in the training recipe and compare actual paired
scores before claiming a benefit. The production frozen builder now also passes
its role explicitly, so `frozen_enable_thinking` is honored during training as
well as evaluation. Historical CLAUSE runs had both thinking flags enabled and
are unaffected by that specific wiring repair.

`--source-ready-no-reread` separately opts in to native
`SP_CLAUSE_SOURCE_READY_NO_REREAD=1` in training and evaluation. The evaluation
manifest and checkpoint comparison record the intervention, and saved predictions
from another mode cannot be resumed as if they used it. Native source visibility,
authenticity and context checks decide whether redundant source-read tools can
be omitted for a particular request; enabling the flag does not certify audit
completion or quotation correctness. This remains an experimental delivery mode
until its full paired cohort passes the quality and completion gates.

`--compact-reporter` separately registers `SP_CLAUSE_COMPACT_REPORTER=1` in
training/evaluation environment, inference manifests, resume checks and paired
checkpoint provenance. Native strict-scope checks and the installed harness
revision determine whether the specialized CLAUSE role applies. It preserves
execution boundaries, public-schema delivery, native source/quotation/status
checks and the unmodified skill. It is not a new successful experiment result.

`python -m experiments.dcc_clause_repair_20261119.calibrate --config TRAIN_JSON
--endpoints PRIVATE_ENDPOINTS_JSON --output FRESH_LOCAL_OUTPUT --workers 16`
collects one original-train-only batch of eight questions and eight trajectories
each, with no optimizer update. Use the held-out-excluding preparation command
first, and an owned persistence/monitoring wrapper. It records all infrastructure
failures without resampling, native completion, reward and within-question
advantage variation. Calibration is a training diagnostic, not a held-out score;
its reward is not evidence that subsequent RL improves evaluation quality.

`--frozen-repetition-penalty` optionally sends provider repetition control only
on frozen specialist routes. It defaults to absent; Central rollout sampling and
training likelihood calculations are unchanged. The effective value is recorded
in evaluation manifests, paired comparisons and training metrics. Providers must
support this parameter. `--no-frozen-enable-thinking` independently disables
frozen thinking in newly prepared training/evaluation configs. Verify actual
server grammar behavior with that mode before claiming syntax enforcement.
These controls require fresh same-protocol inference; old answers are not relabeled.

`stability.example.json` records the portable v36 settings, without endpoints,
paths, credentials or dataset identities. Merge `training_overrides` into a fresh
held-out-excluding prepared configuration, and apply `native_environment` to the
new training and evaluation processes. `runtime` describes the host allocation
and predeclared checks; it is not a `TrainingConfig` field. Collect the complete
train-only calibration before constructing an optimizer. The example is a
stability candidate, not a validated quality improvement. Preserve thinking
with the deployed qwen3 reasoning parser until nonthinking grammar activation
has been verified independently.

Declare endpoint replica allocations and concurrency limits in your private
endpoint manifest before starting calibration or training, and persist launch
arguments outside Git.
