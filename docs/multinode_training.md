# Multi-node training

The StackPlanner CLI attaches to an existing Ray cluster and runs the existing
slime/Megatron trainer. `ray_address: auto` requires a discoverable cluster;
otherwise supply `${RAY_HEAD_IP}:${RAY_HEAD_PORT}`. The training command never
starts or stops a Ray head or worker.

The repository includes `configs/multinode_single.yaml` and
`configs/multinode_actor2_rollout1.yaml` as starting examples. Prepare a configuration
with your model architecture, resource dimensions, routable services and staged
inputs. Example values describe no deployment; both presets default to dry-run.

| Setting | Configuration contract |
| --- | --- |
| Actor capacity | `num_nodes * gpus_per_node` |
| Actor parallelism | `TP * PP * CP * DP` must equal actor world size |
| Rollout capacity | `rollout_num_nodes * rollout_gpus_per_node` |
| Rollout engines | Each uses `rollout_tensor_parallel_size` GPUs |
| Adapter | Routable rollout-manager address; ephemeral port supported |
| Router | Managed by slime unless an external router is explicitly selected |
| Checkpoint output | Existing common writable output namespace |

Actor world size must equal `num_nodes * gpus_per_node = TP * PP * CP * DP`. All sizes must be positive integers. Expert parallelism must divide `world_size / (TP * PP)`. Global batch size is `rollout_batch_size * samples_per_prompt`, must divide evenly across DP, and is also checked against the effective Megatron microbatch size. Megatron performs its own model-shape and sequence-parallel validation before allocation. Enable sequence parallelism when required by the selected model and dimensions.

Rollout capacity is independent: `rollout_num_nodes * rollout_gpus_per_node`, with `rollout_tensor_parallel_size` GPUs per engine. Omitted values retain the actor GPU count/TP for colocated runs; separate rollout defaults to one host. This bounded implementation supports engines contained within a host, so rollout TP must divide rollout GPUs per host. Colocation requires matching actor and rollout hosts and GPU counts. `fully_async` requires separate resources.

`actor_node_ips` and `rollout_node_ips` accept IPs or resolvable hostnames. Without explicit lists, preflight selects live hosts deterministically from the cluster. Separate rollout selects distinct hosts by default. When both role lists are explicit, they may share hosts while reserving separate GPU bundles. Preflight adds both roles' GPU and CPU requirements on a shared host, including one headroom CPU per role; colocated and single-role layouts are counted once. It never silently borrows actor GPUs. One constrained Ray placement group reserves the resources using Ray's existing `node:<IP>` resources. The original slime GPU discovery remains in use, and bundle ordering keeps the actor ranks together before the rollout bundles, including when host IP ordering differs from role ordering. The rollout manager runs on the first rollout host. The native placement helper accepts only a GPU total and uses PACK followed by global IP/GPU sorting; it exposes no actor/rollout node selectors or rollout-manager affinity setting. The CLI therefore adapts that helper and manager creation inside the checked trainer subprocess, using existing Ray placement resources and native InfoActor discovery. Default single-node runs bypass this adaptation. The actor group still creates global ranks, the rank-zero rendezvous address, and Megatron distributed initialization through the existing `RayTrainGroup` and `TrainRayActor`.

Use a routable IPv4 hostname/address for `adapter_host` on the first rollout host in a multihost run. This existing setting is both the bind address and the address advertised by the episode factory; `0.0.0.0` cannot be advertised. Port zero allocates an ephemeral adapter port there. No separate adapter service is introduced. Search-R1 and frozen-model URLs must also be routable from the rollout manager. `configs/multinode_services.yaml` provides service configuration fields; replace example addresses with caller-supplied routable endpoints.

`sglang_router_host: auto` lets slime start its router on the rollout manager's routable address. Historical loopback defaults keep this managed behavior for single-host runs. An explicit non-loopback router host is passed as `--sglang-router-ip` and means an already running external router. `sglang_router_port` is always passed. Independent runs on a shared host need distinct router ports and distinct 1024-port engine blocks, configured with `sglang_engine_port_base`.

Stage the repository, Megatron checkout, Python environment, tokenizer, model
weights, reference/resume checkpoint, configuration and data at compatible paths
on every selected host. The CLI does not copy files or install environments.
Resolve symlinks and their targets when staging. Use explicit placeholder variables
for local checks, for example:

```bash
cd "${REPO_ROOT:?Set the repository root}"
ssh "${ACTOR_HOST:?Set an actor host}" \
  'test -d "${REPO_ROOT:?Set the remote repository root}"'
ssh "${ROLLOUT_HOST:?Set a rollout host}" \
  'test -d "${REPO_ROOT:?Set the remote repository root}"'
getent hosts "${ACTOR_HOST}" "${ROLLOUT_HOST}" "${SERVICE_HOST:?Set a service host}"
source scripts/training_env.sh
```

The quoted remote commands require `REPO_ROOT` in each remote shell. Identical
pathnames alone do not prove that files or mounts are shared.

Code/model/data may be independent staged copies. The existing Megatron distributed checkpoint writer and the resolved configuration/metrics use a common output namespace. For multiple hosts, configure an existing output mount writable at the same path on all selected hosts, such as the example `${CHECKPOINT_OUTPUT}`. Preflight writes a temporary marker in the nearest existing output ancestor and requires every selected host to read its exact contents and report write access. Independent empty directories with the same pathname fail this check. Create/mount the intended output root before preflight. This change does not install or launch a filesystem service. A deployment with only independent local disks must provide an output mount before using this checkpoint path.

Preflight compares Python executable/version, Ray/PyTorch/SGLang/Transformer Engine versions, imports the actual training packages, hashes Python source and configuration/data files, and checks checkpoint/tokenizer file inventories. Weight shards are checked for presence and matching sizes; large weight files are not fully hashed. It checks each selected host's registered GPU/CPU capacity, aggregate free Ray GPUs, and physical GPU count; actual per-device memory is reported in MiB without imposing a model-independent memory threshold. Explicit NCCL/Gloo socket-interface settings must select usable interfaces on each host. `NCCL_*`, `GLOO_*`, and `UCX_*` settings propagate through the job environment; `CUDA_DEVICE_MAX_CONNECTIONS=1` is set for TP/CP. Preflight checks adapter binding and TCP access to service endpoints on the rollout-manager host. The existing Search-R1 retrieval health gate still runs before training.

These checks run in bounded CPU tasks on the existing cluster and reserve zero GPUs. They can import CUDA libraries but do not load model weights or initialize a distributed GPU training job. Temporary marker files are removed. A static command preview performs local checks; `--cluster-preflight` adds the live checks. Default single-node runs invoke the native trainer directly and add no Ray-worker import or file-visibility checks. Multihost runs, explicit node placement, and explicit `--cluster-preflight` use the launch wrapper, which repeats live checks and validates the arguments returned by slime/Megatron's actual parser before constructing the placement group. Forwarded arguments cannot replace managed topology, model/data/output paths, router, tokenizer, or batch settings. A busy placement group fails after `preflight_timeout_seconds` rather than waiting indefinitely. Available resources can change after preflight; per-node bundle constraints and the bounded placement wait are the final reservation check.

Single-host commands, after the cluster and services exist:

```bash
python train_stackplanner.py --config configs/multinode_single.yaml --print-command
python train_stackplanner.py --config configs/multinode_single.yaml --cluster-preflight --print-command
python train_stackplanner.py --config "${SINGLE_HOST_CONFIG:?Set a prepared config}" --no-dry-run --run-id "${RUN_ID:?Choose a unique run ID}"
```

Multi-host commands, after staging the selected hosts and output namespace:

```bash
export RAY_ADDRESS="${RAY_HEAD_IP:-192.0.2.10}:${RAY_HEAD_PORT:?Set the Ray port}"
SP_RAY_MODE=reuse SP_RAY_ADDRESS="$RAY_ADDRESS" bash scripts/start_local_training_ray.sh
python train_stackplanner.py --config "${MULTINODE_CONFIG:?Set a prepared config}" --ray-address "$RAY_ADDRESS" --cluster-preflight --print-command
python train_stackplanner.py --config "$MULTINODE_CONFIG" --ray-address "$RAY_ADDRESS" --no-dry-run --run-id "${RUN_ID:?Choose a unique run ID}"
```

Set `SP_ENV_PREFIX` before sourcing the environment or invoking the Ray helper if the environment lives elsewhere. With an explicit `SP_RAY_ADDRESS` or `RAY_ADDRESS`, the helper reuses that cluster or fails. `SP_RAY_MODE=reuse` also prohibits automatic startup when no address is set. Its historical no-address `auto` mode still starts a local head if none exists. Operators creating an allocation can explicitly select `head` or `worker`; worker mode requires a head address and joins with `ray start --address`, without `--head`. `SP_RAY_NODE_IP`, `SP_RAY_NUM_GPUS`, and `SP_RAY_PORT` configure startup. The helper has no stop operation. Never use an independent head on a host already assigned to a shared cluster.

CPU regression command:

```bash
PYTHONPATH=slime python -m pytest tests/test_multinode_training.py tests/test_sp_training_cli.py tests/test_ole.py tests/test_stackplanner_effective_sampling_guard.py tests/test_public_configs.py tests/test_slime_environment_install.py -q
```

The CPU suite uses Ray scheduling and shell-executable doubles. Assertions cover
the launch path, native-parser guard, constrained placement, independent rollout
dimensions, endpoint restrictions, missing repositories, environment/content
mismatches, output visibility and reuse without startup. Preflight and CPU fixtures
do not certify collective connectivity, optimizer/gradient behavior, cross-host
weight transfer, checkpoint recovery or performance.

The reused implementation is the repository's existing `slime/train.py` /
`train_async.py`, `slime/ray/placement_group.py`, `actor_group.py`, `train_actor.py`
and `rollout.py`. The scheduling/launch adaptation lives in the plugin CLI;
no trainer, collective implementation, framework or service is replaced.

## When a rollout produces several training segments

The global batch counts rollouts. Each routing group within a step needs an
equal number of nonempty micro-batches on every data-parallel rank. With
virtual pipeline parallelism, each rank also needs a multiple of the pipeline
group size. FLOPs balancing distributes work within each route.

For dynamic batching, the scheduler splits packed bins to reach the next
aligned count. If that would require more bins than segments, it retries
first-fit once in decreasing length order, using the same token budget.
It never repeats or drops a segment to fill a rank.

For a dense text actor with ordinary policy loss, TP and DP only, an
unalignable dynamic step can opt into `--pad-dp-microbatches`. Each rank
still needs real work. A missing final slot runs a short masked forward
and a zero-gradient backward for synchronization. It adds no rollout, log
probability, training token or reporting weight. This fallback does not
apply to routed batches, MoE, MTP, critics or custom training batch hooks.
A custom loss can opt in with `loss.supports_dp_padding = True` if it is
importable on the rollout owner, has no DP collectives and can skip a slot
without changing native metric reduction. All other restrictions still apply.

For example, three lengths of five tokens cannot fit into two nonempty
micro-batches under a budget of eight. The error reports the required
alignment and the combined length of the two shortest segments. Compare
this with the effective budget (`max_tokens_per_gpu * CP`) and check memory
before raising the limit. If a route itself has fewer samples than the
alignment multiple, adjust the group size or parallel layout instead.
A failed greedy retry does not prove that no other packing exists.
