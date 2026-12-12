The StackPlanner CLI attaches to an existing Ray cluster and runs the existing slime/Megatron trainer. `ray_address: auto` requires a discoverable cluster; use a head address such as `10.0.0.1:6379` when submitting from elsewhere. The training command never starts or stops a Ray head or worker.

`configs/multinode_single.yaml` is a one-GPU, one-update example using the same single-host defaults as experiment A. `configs/multinode_actor2_rollout1.yaml` uses node-0 and node-1 for the actor, node-2 for rollout, and existing frozen-model/Search-R1 endpoints on node-3. Each allocation host has eight GPUs. The example architecture is Qwen2.5-3B-Instruct, matching the existing public preset; substitute locally staged model paths and matching Megatron architecture arguments for another model. Both examples default to dry-run.

| Setting | Single host | Actor on two hosts |
| --- | --- | --- |
| Actor GPUs | 1 | 2 × 8 |
| Actor TP / PP / CP / DP | 1 / 1 / 1 / 1 | 2 / 2 / 1 / 4 |
| Rollout GPUs | Same GPU, offloaded between phases | 1 × 8 on node-2 |
| Rollout TP | 1 | 2, four engines |
| Adapter | Loopback, ephemeral port | node-2, ephemeral port |
| Router | Managed by slime | Managed by slime |
| Checkpoint output | Local run directory | Existing shared writable output directory |

Actor world size must equal `num_nodes * gpus_per_node = TP * PP * CP * DP`. All sizes must be positive integers. Expert parallelism must divide `world_size / (TP * PP)`. Global batch size is `rollout_batch_size * samples_per_prompt`, must divide evenly across DP, and is also checked against the effective Megatron microbatch size. Megatron performs its own model-shape and sequence-parallel validation before allocation. The two-host example enables sequence parallelism.

Rollout capacity is independent: `rollout_num_nodes * rollout_gpus_per_node`, with `rollout_tensor_parallel_size` GPUs per engine. Omitted values retain the actor GPU count/TP for colocated runs; separate rollout defaults to one host. This bounded implementation supports engines contained within a host, so rollout TP must divide rollout GPUs per host. Colocation requires matching actor and rollout hosts and GPU counts. `fully_async` requires separate resources.

`actor_node_ips` and `rollout_node_ips` accept IPs or resolvable hostnames. Without explicit lists, preflight selects live hosts deterministically from the cluster. Separate rollout uses distinct hosts; it never silently borrows actor GPUs. One constrained Ray placement group reserves the resources using Ray's existing `node:<IP>` resources. The original slime GPU discovery remains in use, and bundle ordering keeps the actor ranks together before the rollout bundles, including when host IP ordering differs from role ordering. The rollout manager runs on the first rollout host. The native placement helper accepts only a GPU total and uses PACK followed by global IP/GPU sorting; it exposes no actor/rollout node selectors or rollout-manager affinity setting. The CLI therefore adapts that helper and manager creation inside the checked trainer subprocess, using existing Ray placement resources and native InfoActor discovery. Default single-node runs bypass this adaptation. The actor group still creates global ranks, the rank-zero rendezvous address, and Megatron distributed initialization through the existing `RayTrainGroup` and `TrainRayActor`.

Use a routable IPv4 hostname/address for `adapter_host` on the first rollout host in a multihost run. This existing setting is both the bind address and the address advertised by the episode factory; `0.0.0.0` cannot be advertised. Port zero allocates an ephemeral adapter port there. No separate adapter service is introduced. Search-R1 and frozen-model URLs must also be routable from the rollout manager. The two-host preset uses `configs/multinode_services.yaml`, whose example service host is node-3. Set these to the actual running services.

`sglang_router_host: auto` lets slime start its router on the rollout manager's routable address. Historical loopback defaults keep this managed behavior for single-host runs. An explicit non-loopback router host is passed as `--sglang-router-ip` and means an already running external router. `sglang_router_port` is always passed. Independent runs on a shared host need distinct router ports and distinct 1024-port engine blocks, configured with `sglang_engine_port_base`.

Stage the repository, Megatron checkout, training Python environment, tokenizer, HF weights, reference/resume checkpoint, runtime configuration, and data at identical absolute paths on every selected host. A repository present on node-0 does not imply it is present on node-1 or node-2. The CLI does not copy files, install environments, or assume these paths are mounted remotely. Resolve symlinks and their targets when staging. Verify DNS and paths before running preflight, for example:

```bash
cd /home/aiscuser/zzx/SP/harness/Harness-RL
ssh node-1 'test -d /home/aiscuser/zzx/SP/harness/Harness-RL/slime'
ssh node-2 'test -d /home/aiscuser/zzx/SP/harness/Harness-RL/slime'
getent hosts node-0 node-1 node-2 node-3
source scripts/training_env.sh
```

Code/model/data may be independent staged copies. The existing Megatron distributed checkpoint writer and the resolved configuration/metrics use a common output namespace. For multiple hosts, configure an existing output mount writable at the same path on all selected hosts, such as the example `/mnt/shared/harness-rl-outputs`. Preflight writes a temporary marker in the nearest existing output ancestor and requires every selected host to read its exact contents and report write access. Independent empty directories with the same pathname fail this check. Create/mount the intended output root before preflight. This change does not install or launch a filesystem service. A deployment with only independent local disks must provide an output mount before using this checkpoint path.

Preflight compares Python executable/version, Ray/PyTorch/SGLang/Transformer Engine versions, imports the actual training packages, hashes Python source and configuration/data files, and checks checkpoint/tokenizer file inventories. Weight shards are checked for presence and matching sizes; large weight files are not fully hashed. It checks each selected host's registered GPU/CPU capacity, aggregate free Ray GPUs, and physical GPU count; actual per-device memory is reported in MiB without imposing a model-independent memory threshold. Explicit NCCL/Gloo socket-interface settings must select usable interfaces on each host. `NCCL_*`, `GLOO_*`, and `UCX_*` settings propagate through the job environment; `CUDA_DEVICE_MAX_CONNECTIONS=1` is set for TP/CP. Preflight checks adapter binding and TCP access to service endpoints on the rollout-manager host. The existing Search-R1 retrieval health gate still runs before training.

These checks run in bounded CPU tasks on the existing cluster and reserve zero GPUs. They can import CUDA libraries but do not load model weights or initialize a distributed GPU training job. Temporary marker files are removed. A static command preview performs local checks; `--cluster-preflight` adds the live checks. Default single-node runs invoke the native trainer directly and add no Ray-worker import or file-visibility checks. Multihost runs, explicit node placement, and explicit `--cluster-preflight` use the launch wrapper, which repeats live checks and validates the arguments returned by slime/Megatron's actual parser before constructing the placement group. Forwarded arguments cannot replace managed topology, model/data/output paths, router, tokenizer, or batch settings. A busy placement group fails after `preflight_timeout_seconds` rather than waiting indefinitely. Available resources can change after preflight; per-node bundle constraints and the bounded placement wait are the final reservation check.

Single-host commands, after the cluster and services exist:

```bash
python train_stackplanner.py --config configs/multinode_single.yaml --print-command
python train_stackplanner.py --config configs/multinode_single.yaml --cluster-preflight --print-command
python train_stackplanner.py --config configs/multinode_single.yaml --no-dry-run --run-id single-check-001
```

Two actor hosts and a separate rollout host, after staging all three hosts and the output mount:

```bash
export RAY_ADDRESS=10.0.0.1:6379
SP_RAY_MODE=reuse SP_RAY_ADDRESS="$RAY_ADDRESS" bash scripts/start_local_training_ray.sh
python train_stackplanner.py --config configs/multinode_actor2_rollout1.yaml --ray-address "$RAY_ADDRESS" --cluster-preflight --print-command
python train_stackplanner.py --config configs/multinode_actor2_rollout1.yaml --ray-address "$RAY_ADDRESS" --no-dry-run --run-id actor2-check-001
```

Set `SP_ENV_PREFIX` before sourcing the environment or invoking the Ray helper if the environment lives elsewhere. With an explicit `SP_RAY_ADDRESS` or `RAY_ADDRESS`, the helper reuses that cluster or fails. `SP_RAY_MODE=reuse` also prohibits automatic startup when no address is set. Its historical no-address `auto` mode still starts a local head if none exists. Operators creating an allocation can explicitly select `head` or `worker`; worker mode requires a head address and joins with `ray start --address`, without `--head`. `SP_RAY_NODE_IP`, `SP_RAY_NUM_GPUS`, and `SP_RAY_PORT` configure startup. The helper has no stop operation. Never use an independent head on a host already assigned to a shared cluster.

CPU regression command:

```bash
PYTHONPATH=slime /tmp/sprl-1212-cpu/bin/python -m pytest tests/test_multinode_training.py tests/test_sp_training_cli.py tests/test_ole.py tests/test_stackplanner_effective_sampling_guard.py tests/test_public_configs.py tests/test_slime_environment_install.py -q
```

The regression suite mocks Ray connection/scheduling and the shell's Ray executable. It verifies the launch path, actual-parser guard, role/node-constrained placement, independent rollout dimensions, endpoint restrictions, missing peer repositories, environment/content mismatches, output visibility, and reuse without startup. No Ray runtime or GPU training processes were started for this change. Real NCCL/RDMA connectivity, distributed optimizer/gradient behavior, cross-host SGLang weight broadcast, two-node participation, weight changes, checkpoint save/resume, and throughput remain unverified. The preflight does not certify those GPU behaviors or a speedup.

The reused implementation is the repository's existing `slime/train.py` / `train_async.py`, `slime/ray/placement_group.py`, `actor_group.py`, `train_actor.py`, and `rollout.py`; the bounded scheduling/launch adaptation lives in the owned plugin CLI. No trainer, collective implementation, framework, or service was replaced.
