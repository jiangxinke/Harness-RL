# Shared NBA / CLAUSE / FinRE LoRA

Train one Qwen3-30B-A3B Central-only LoRA and evaluate that same adapter on all
three datasets. FinAuditing is restricted to FinRE because the requested metric
is classification accuracy. Specialists remain frozen.

`task_interfaces.py` owns dataset selection, metrics and host-only routing;
`prepare.py` creates machine-local resolved configs and the mixed JSONL;
`evaluate_mixed.py` runs all three native evaluations with a single adapter path.
Prepared data, credentials, endpoints, logs, weights and resolved machine paths
must stay outside Git.

The current experiment trains one shared adapter for 100 effective updates.
Historical demonstration exports are separate from this training run. `curate_demo.py`
extracts explicitly score-aware examples from existing paired evaluations and
copies original answers/scores unchanged. These curated examples are not a
random-sample benchmark or results from a newly mixed-trained adapter.

Historical demonstrations support independent `--nba-count`, `--finre-count`
and `--clause-count` values. `--classification-policy minimal-target-demo`
deliberately selects the smallest RL correct-count above the external numeric
target, preferring two wrong-to-correct examples, shared successes and shared
failures. Reports expose the exact pair counts and this target-aware selection;
these numbers must not be presented as a fresh or independently sampled test.
An explicit `--clause-selection` can reuse a previously documented CLAUSE list.

- 8 distinct questions per update, 8 trajectories each, 64 episodes.
- Rotate question quotas 3/3/2; each dataset receives exactly 8 question slots
  per three updates despite different corpus sizes.
- Budget: 100 effective updates, approximately 267 sampled question slots per dataset
  before any zero-variance resampling. Checkpoints and metrics are persistent.
- GRPO/PPO clipping, Central LoRA rank 16 / alpha 32, LR 3e-6 with five-update
  warmup and cosine decay; context limit 73,728, training response limit 8,192.
- Native NBA/FinRE accuracy rewards. New preparation defaults to the existing
  native alignment-F1 times matched-group ROUGE-L reward for CLAUSE, so extra
  unmatched predictions and missed groups reduce reward. The historical
  100-update experiment used matched-group ROUGE-L alone; reproduce it with
  `--clause-reward matched-rouge-l`. Native offline scoring is unchanged.
  Record CLAUSE coverage/miss/extra to expose conditional-metric tradeoffs.
- FinRE execution guidance requires taxonomy roles and evidence for the two
  named concepts before accepting a delegated category. Raw-model and RL
  evaluations must use identical guidance; record its version and any training
  deployment boundary. Prompt changes are distinct from the paired RL gain.
- Thinking, public source prefetch and native 64-action/12-12-8 recovery budgets
  apply consistently during training and evaluation. No reference labels or
  private dataset IDs are added to model messages.
- Fix 21 final questions per dataset before inference; exclude their IDs,
  groups and exact CLAUSE contract identities from training. NBA uses seven
  questions per complexity level. Separate 21-question validation selections
  are used for checkpoint selection; final test answers do not guide training.
- The requested SP/SP+RSI values are external targets. Since their question
  lists were unavailable, they are not a paired same-question baseline.
  Success thresholds are NBA >=7/21, FinRE >=19/21 and native CLAUSE ROUGE-L
  >0.649; these are objectives, not established results.

Prepare once, supplying local paths explicitly:

```bash
python experiments/dcc_mixed_20261111/prepare.py \
  --source-root "$SOURCE_ROOT" --output "$RUN_ROOT/prepared" \
  --save-root "$SAVE_ROOT" --repo-root "$REPO_ROOT" --server "$ACTOR_SERVER"
```

The common trainer automatically routes tagged rows to their dataset config:

```bash
torchrun --standalone --nproc_per_node="$TRAIN_GPUS" \
  experiments/dcc_20261104/train_lora.py \
  --config "$RUN_ROOT/prepared/mixed-train.json" --server "$ACTOR_SERVER" \
  --endpoints "$RUN_ROOT/endpoints.json" \
  --steps 100 --fully-async --cosine-lr --warmup-steps 5 --workers 64 \
  --local-root "$RUN_ROOT/training-staged"
```

Each episode executes the original native dataset plugin and its own trusted
reward/bundle, while a shared adapter publication supplies the actor weights.
The loss temperature must remain the same in all dataset configs. Worker
configuration is restored after every episode, including exceptions.

Evaluate once for all three datasets (`--phase validation` chooses validation):

```bash
python experiments/dcc_mixed_20261111/evaluate_mixed.py \
  --recipe "$RUN_ROOT/prepared/recipe.json" --server "$ACTOR_SERVER" \
  --adapter "$SAVE_ROOT/mixed-v1/final-adapter" \
  --output "$SAVE_ROOT/evaluation/final" --local-root "$RUN_ROOT/evaluation" \
  --scoring-python "$CLAUSE_SCORING_PYTHON"
```

Use `--serving-node` when the evaluation controller and serving process run on
different hosts. Omit `--adapter` to measure the raw model with the same inputs,
guidance and sampling. Original failures and allowed one-time delivery recovery
are preserved separately; completed wrong answers and policy failures are not
regenerated. Every accuracy denominator stays 21. CLAUSE reports native
matched-document ROUGE-L alongside its denominator and a supplementary
all-question score with unmatched documents counted as zero.

Allocate separate GPU pools for FSDP updates and rollout inference engines
sized to your available hardware. The private endpoint manifest is a JSON list of `{server, host}`
objects. Each publication sends identical LoRA weights to every engine. Async training
prefetches the next 64-episode batch during the current update, with at most
one update of policy lag. The previous adapter is unloaded only after its
entire batch finishes. See [async training](../../docs/async_training.md) for
configuration, resume behavior and overlap metrics. Actors and frozen specialists share their assigned engine;
only actors receive the adapter. No machine addresses belong in Git.

Record completion rate, reward components, per-question variance and active
question-group rate for each dataset, plus global loss, KL diagnostics, gradient
norm, parameter delta, token counts and timings. `supervise.py` supports
`after_updates` dependencies so validation can run at updates 5/10/20/40/60/80/100.
`audit.py` writes a durable audit every 1,800 seconds. A separate service watcher
checks inference health every 120 seconds. Audits include completed mixed-set
scores and flag empty or unscored deliveries. An owned training job can opt in
to stalled-progress recovery with `restart_after_stale_seconds` (2,700) and
`target_updates` (100). This uses the existing bounded restart budget and the
last complete optimizer/RNG checkpoint; final persistence is exempt.

`finish_experiment.py` selects one common adapter on validation by empty-output
count, minimum per-dataset gain and mean gain, then measures all three fixed
test sets. Selection also protects CLAUSE matched-document coverage and its
all-question score. The final report includes paired raw-model deltas and NBA level
accuracies. External SP/RSI numbers remain objectives with unknown question lists.
Empty or unscored final deliveries preserve the report for diagnosis and block
the experiment-completion marker.

Use `dcc_20261104/stage_training.py` to keep artifact and log writes out of the
compute ranks when shared storage has slow metadata operations. Its private
runtime JSON supplies `command`, `local_output`, `persistent_output`, `state`
and `snapshot_seconds` (120 recommended). Dataset training configs must share
the local output root and run ID. Incremental archives preserve changed files;
closed optimizer checkpoints are also materialized as ordinary directories.
The durable training-completion marker is committed after the final snapshot.
Supervision reads local progress and logs and checks dependencies before
probing queued evaluations. Infrastructure retries are bounded; reward and
validation problems are exposed for diagnosis, never replaced with invented
scores or changes to the fixed test list.
