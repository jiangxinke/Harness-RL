# Complete-group rollout comparison

`scripts/benchmark_partial_rollout.py` measures rollout scheduling against an
**already running, explicitly selected SGLang HTTP endpoint**. It starts no
SGLang server, Ray cluster, model engine or optimizer. Run it only when the coordinator
allocates the endpoint. [Qwen3-8B validation](validation_20261212.md) records a real
fixed-workload measurement and its limits; this protocol also has CPU fixtures.

Native logging already covers rollout duration, response tokens and prefix-cache
statistics. The additional report supplies finite-dataset identity conservation,
per-batch category composition, completion-to-delivery delay and consumer-side
queue snapshots. Server recomputation and retry counts are unavailable through
these Sample observations and remain JSON `null`.

Both modes use the native `GenerateState`, local tokenizer, `RolloutDataSource`
and `generate_and_rm_group`, including configured custom generation, reward and
sample hooks. The finite adapter caps reads at the dataset size without wrapping
epochs. It does not change the production data source or worker.

- `baseline` submits one fixed batch with `asyncio.gather` and admits the next
  batch after every group in the current batch finishes.
- `fully_async` uses the existing `AsyncRolloutWorker` scheduler and its combined
  active/ready bound. A small subclass observes its completion callback and closes
  the script's HTTP client on the owning event loop; scheduling calls the original
  worker loop. The consumer collects exact batches from its completed queue.

Both arms finish **all groups**, including the final smaller batch. A finite source
returning no more samples does not stop the native worker; the script targets the
exact dataset group count. Success requires no missing or duplicate group/root
identities and no unconsumed queue entries. It pauses admission with `drain=True`
and closes only its own registered consumer in `finally`. There is no global
abort, cache flush, weight publication or automatic episode replay. Draining can
wait for a long live episode. Failed runs exit with an exception and do not write
a successful result artifact.

## Fixed workload and execution

Use the same immutable JSONL, local model/tokenizer directory, endpoint, native
argument JSON and CLI parameters for both arms. Every row must contain a `prompt`,
`label`, and unique nonempty `metadata.benchmark_id` plus
`metadata.benchmark_bucket`. The default label reward is native F1, temperature is
zero, top-p is one, and native chat templating is enabled. Native argument JSON
can select other existing reward or generation hooks.

For example, save this fixed illustrative workload as `mix.jsonl` before either
run. The bucket is a declared workload category; verify actual token lengths in
the reports rather than assuming these prompts produce a particular duration.

```jsonl
{"prompt":"List integers 1 through 96, separated by spaces. Then write FINAL: 96.","label":"96","metadata":{"benchmark_id":"long-0","benchmark_bucket":"long"}}
{"prompt":"What is 2 + 2? Reply with only the integer.","label":"4","metadata":{"benchmark_id":"short-1","benchmark_bucket":"short"}}
{"prompt":"What is 3 + 4? Reply with only the integer.","label":"7","metadata":{"benchmark_id":"short-2","benchmark_bucket":"short"}}
{"prompt":"List integers 97 through 192, separated by spaces. Then write FINAL: 192.","label":"192","metadata":{"benchmark_id":"long-3","benchmark_bucket":"long"}}
{"prompt":"What is 5 + 6? Reply with only the integer.","label":"11","metadata":{"benchmark_id":"short-4","benchmark_bucket":"short"}}
{"prompt":"What is 7 + 8? Reply with only the integer.","label":"15","metadata":{"benchmark_id":"short-5","benchmark_bucket":"short"}}
```

These commands issue real generation requests; the coordinator must schedule
them. Set `BENCH_MODEL` to the actual local directory matching the server model,
`BENCH_ENDPOINT` to its HTTP origin, and `BENCH_PYTHON` to the existing rollout
environment Python. The endpoint must expose native `/generate`, without a `/v1`
suffix; HTTP is the interface supported by the native generator here.

```bash
PYTHONPATH=slime "$BENCH_PYTHON" scripts/benchmark_partial_rollout.py \
  --mode baseline --dataset mix.jsonl --model "$BENCH_MODEL" \
  --endpoint "$BENCH_ENDPOINT" --output baseline.json \
  --batch-size 2 --concurrency 2 --n-samples-per-prompt 1 \
  --group-prefetch-factor 1 --max-new-tokens 256

PYTHONPATH=slime "$BENCH_PYTHON" scripts/benchmark_partial_rollout.py \
  --mode fully_async --dataset mix.jsonl --model "$BENCH_MODEL" \
  --endpoint "$BENCH_ENDPOINT" --output fully_async.json \
  --batch-size 2 --concurrency 2 --n-samples-per-prompt 1 \
  --group-prefetch-factor 1 --max-new-tokens 256
```

Use a fresh output name for every repetition. Each arm is a separate process to
avoid sharing native singleton state or HTTP event loops across arms. Repeat with
reversed order under the same externally managed server/cache conditions; do not
run the two arms concurrently against a shared endpoint. There is no automatic
warmup or cache reset. Local tokenizer loading and workload preparation finish
before the timed interval, and Hugging Face offline mode prevents downloads.
The supplied endpoint/model pairing is recorded but not independently verified.

`--concurrency` is the aggregate native request cap for the selected endpoint;
the benchmark models one HTTP pool, without GPU-count-based scaling. The worker's
group pool is the production calculation
`max(1, concurrency // n_samples_per_prompt) * group_prefetch_factor`.
`--max-new-tokens` becomes native `rollout_max_response_len`; choose it so the
actual prompt and response fit the model and server limits. There is no forced
minimum response length or fabricated continuation.

For example, select the existing native SSE hook with a JSON object of native
argument names. Its output mode must match the running server:

```json
{
  "custom_generate_function_path": "slime.rollout.sglang_streaming_rollout.generate_streaming",
  "sglang_incremental_streaming_output": false,
  "rollout_temperature": 0.0,
  "rollout_top_p": 1.0
}
```

Optional `custom_rm_path` and
`rollout_sample_hook_path` entries accept existing native hooks for other workloads.
Pass the file with `--native-args hook-args.json` to both commands, with the same
existing hook environment/configuration. No SP or DeerFlow import
is required by the script itself. A selected custom hook retains its original
runtime and startup behavior. Use hooks that connect to the allocated services;
this benchmark does not prepare or manage additional services. Custom hooks own
their sampling/token budget. The CLI controls dataset/model/origin,
batch size, aggregate concurrency, sample count, group prefetch factor and native
response cap. Those settings override the JSON. Dataset shuffling/filtering,
partial interruption and distributed Ray POST are disabled for this finite
comparison. Custom hooks that ignore native sampling arguments require a
separate check of their resolved configuration for equal budgets.

## Report interpretation

| Field | Observation |
| --- | --- |
| `dataset_sha256`, `native_args` | Raw input file hash and effective native namespace |
| `groups[].id`, `group_id`, `sample_indices` | Stable row/group identities and native root sample indices |
| `prompt_sha256`, `prompt_token_ids_sha256`, `prompt_tokens` | Canonical compact JSON SHA-256 of the chat-rendered prompt and real local tokenizer IDs; initial prompt length per root |
| `complete_groups`, `delivered_groups`, `conserved` | Finished and delivered group counts; all input groups must be delivered exactly once |
| `input_bucket_counts`, `completed_bucket_counts`, `delivered_bucket_counts` | Whole-run category conservation, including every tail group |
| `response_tokens`, `effective_response_tokens` | Retained response IDs and native loss-mask count, summed over output leaves, including segmented fan-out |
| `output_samples[].weight_versions` | Unmodified Sample version observations; an empty list means no version was observed |
| `rollout_wall_seconds` | Monotonic time from scheduling start through delivery of the final dataset group; excludes setup and final consumer cleanup |
| `consumer_wait_seconds` | Each batch's measured collection interval, including admission/copying and polling overhead |
| `complete_to_delivery_seconds` | Time from completed generation/reward/hook output to delivery of its complete batch; includes batch barrier hold |
| `queue_before`, `queue_after` | Observed completed-group depth at batch collection boundaries; `null` for the gather baseline |
| `prefix_selection` | Delivered-prefix bucket counts, share minus full-dataset share, and mean initial prompt length |
| `recompute_tokens`, `server_retry_count` | Always `null`: no trustworthy native observation is available here |

Completed means native `COMPLETED` or terminal budget-limited `TRUNCATED`.
Failures and incomplete episodes are not successful groups. Root identity must
survive custom fan-out; extra output leaves do not become extra completed groups.
Retained token counts do not measure discarded server work, retries, repeated
prefill, unobserved partial prefixes or GPU FLOPs. Versions are not replaced with
checkpoint paths or inferred from the current policy; a custom hook remains
responsible for reporting authentic observations. Prompt hashes describe the
initial rendered dataset prompt. For hooks that rewrite prompts or make multiple
model calls, use their existing native traces to audit the subsequent wire inputs.

The output rate is **rollout-only retained tokens per wall second**. There is no
trainer, simulated optimizer delay or weight update, so warm-queue overlap during
actual training and weight-barrier costs are outside this measurement. Faster
early batches may contain more short groups; inspect `prefix_selection`, actual
response lengths and final conservation together. A final category delta of zero
does not imply unbiased intermediate optimizer batches. Actual Qwen optimization,
policy quality, off-policy effects and end-to-end training speed must be compared
using the existing trainers under coordinator control.

## CPU verification

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=slime \
  /tmp/sprl-1212-cpu/bin/python -m pytest -p no:cacheprovider -o addopts= -q \
  tests/test_partial_benchmark_metrics.py
```

Tests use the real native data-source read method, group dispatch and worker
thread, with explicit in-memory generation/state fixtures. They verify counters,
IDs, barriers, the final partial batch,
long-tail conservation and cleanup, not real model tokens or speed. No endpoint
requests, model downloads, GPU execution or optimizer updates are performed.
