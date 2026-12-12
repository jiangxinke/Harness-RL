"""Measure complete-batch barriers against the native continuous rollout worker."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


class Metrics:
    def __init__(self, workload, clock=time.perf_counter):
        identities = [row["id"] for row in workload]
        if not identities or any(not identity for identity in identities) or len(set(identities)) != len(identities):
            raise ValueError("The finite workload must have unique, nonempty benchmark IDs")
        self.workload = workload
        self.clock = clock
        self.started = clock()
        self.groups = {}
        self.batches = []
        self.lock = threading.Lock()

    def admit(self, group):
        gid = group[0].group_index
        with self.lock:
            if gid in self.groups or not 0 <= gid < len(self.workload):
                raise ValueError(f"Duplicate or unexpected admitted group {gid}")
            self.groups[gid] = {
                **self.workload[gid],
                "group_id": gid,
                "sample_indices": [sample.index for sample in group],
                "admitted_seconds": self.clock() - self.started,
            }

    def complete(self, gid, group):
        from slime.rollout.base_types import iter_samples
        from slime.utils.types import Sample

        leaves = list(iter_samples(group))
        with self.lock:
            record = self.groups[gid]
            if "completed_seconds" in record:
                raise ValueError(f"Duplicate completed group {gid}")
            if not leaves or any(s.status not in (Sample.Status.COMPLETED, Sample.Status.TRUNCATED) for s in leaves):
                raise ValueError("The benchmark requires complete groups; it never replays partial episodes")
            if any(s.group_index != gid for s in leaves) or {s.index for s in leaves} != set(record["sample_indices"]):
                raise ValueError(f"Generation changed root sample/group identities for group {gid}")
            if any(s.response_length < 0 or len(s.tokens) < s.response_length for s in leaves):
                raise ValueError("Response token counts must describe actual retained token IDs")
            record.update(
                completed_seconds=self.clock() - self.started,
                response_tokens=sum(s.response_length for s in leaves),
                effective_response_tokens=sum(s.effective_response_length for s in leaves),
                output_samples=[
                    {"index": s.index, "response_tokens": s.response_length, "weight_versions": list(s.weight_versions)}
                    for s in leaves
                ],
            )

    def deliver(self, gids, wait_seconds, queue_before, queue_after):
        with self.lock:
            now = self.clock() - self.started
            for gid in gids:
                record = self.groups[gid]
                if "completed_seconds" not in record or "delivered_seconds" in record:
                    raise ValueError(f"Incomplete or duplicate delivery of group {gid}")
                record["delivered_seconds"] = now
                record["complete_to_delivery_seconds"] = now - record["completed_seconds"]
            selected = [gid for batch in self.batches for gid in batch["group_ids"]] + gids
            self.batches.append(
                dict(
                    group_ids=gids,
                    consumer_wait_seconds=wait_seconds,
                    queue_before=queue_before,
                    queue_after=queue_after,
                    delivered_seconds=now,
                    prefix_selection=self.selection(selected),
                )
            )

    def selection(self, gids):
        expected = Counter(row["bucket"] for row in self.workload)
        actual = Counter(self.workload[gid]["bucket"] for gid in gids)
        return {
            "bucket_counts": dict(actual),
            "bucket_share_delta": {
                bucket: actual[bucket] / len(gids) - count / len(self.workload) for bucket, count in expected.items()
            },
            "mean_prompt_tokens": sum(self.workload[gid]["prompt_tokens"] for gid in gids) / len(gids),
        }

    def report(self):
        delivered = [gid for batch in self.batches for gid in batch["group_ids"]]
        completed = sorted(gid for gid, row in self.groups.items() if "completed_seconds" in row)
        wall = self.batches[-1]["delivered_seconds"] if self.batches else 0
        tokens = sum(self.groups[gid]["response_tokens"] for gid in delivered)
        return dict(
            rollout_wall_seconds=wall,
            complete_groups=len(completed),
            delivered_groups=len(delivered),
            admitted_groups=len(self.groups),
            expected_groups=len(self.workload),
            conserved=sorted(delivered) == completed == list(range(len(self.workload))),
            missing_group_ids=sorted(set(range(len(self.workload))) - set(delivered)),
            input_bucket_counts=dict(Counter(row["bucket"] for row in self.workload)),
            completed_bucket_counts=dict(Counter(self.workload[gid]["bucket"] for gid in completed)),
            delivered_bucket_counts=dict(Counter(self.workload[gid]["bucket"] for gid in delivered)),
            initial_prompt_tokens=sum(
                self.groups[gid]["prompt_tokens"] * len(self.groups[gid]["sample_indices"]) for gid in delivered
            ),
            response_tokens=tokens,
            effective_response_tokens=sum(self.groups[gid]["effective_response_tokens"] for gid in delivered),
            retained_response_tokens_per_second=tokens / wall if wall else None,
            recompute_tokens=None,
            server_retry_count=None,
            groups=[self.groups[gid] for gid in sorted(self.groups)],
            batches=self.batches,
        )


class FiniteSource:
    def __init__(self, native_source, metrics):
        self.native = native_source
        self.metrics = metrics
        self.remaining = len(metrics.workload)

    def get_samples(self, count):
        count = min(count, self.remaining)
        if not count:
            return []
        groups = self.native.get_samples(count)
        if len(groups) != count:
            raise ValueError("Native data source did not return the requested finite groups")
        self.remaining -= count
        for group in groups:
            self.metrics.admit(group)
        return groups

    def add_samples(self, groups):
        raise RuntimeError("This complete-group benchmark cannot replay interrupted episodes")


async def baseline(args, source, metrics, state):
    from slime.rollout.sglang_rollout import generate_and_rm_group

    async def generate(group):
        result = await generate_and_rm_group(args, group, state.sampling_params.copy(), evaluation=False)
        metrics.complete(group[0].group_index, result)

    while source.remaining:
        started = time.perf_counter()
        groups = source.get_samples(args.rollout_batch_size)
        await asyncio.gather(*(generate(group) for group in groups))
        metrics.deliver([g[0].group_index for g in groups], time.perf_counter() - started, None, None)


def fully_async(args, source, metrics, close_http):
    from slime.rollout.fully_async_rollout import AsyncRolloutWorker

    class ObservedWorker(AsyncRolloutWorker):
        def _make_done_cb(self, gid):
            publish = super()._make_done_cb(gid)

            def observed(task):
                if not task.cancelled() and task.exception() is None:
                    try:
                        metrics.complete(gid, task.result())
                    except Exception as error:
                        self.error = error
                publish(task)

            return observed

        async def _loop(self):
            try:
                await super()._loop()
            finally:
                await close_http()

    worker = ObservedWorker(args, source, concurrency=args.sglang_server_concurrency)
    source.native.register_consumer("partial_benchmark", worker)
    delivered = 0
    try:
        worker.start()
        while delivered < len(metrics.workload):
            started = time.perf_counter()
            before = worker.queue_size()
            target = min(args.rollout_batch_size, len(metrics.workload) - delivered)
            selected = []
            while len(selected) < target:
                selected.extend(worker.get_completed_groups(limit=target - len(selected)))
                if len(selected) < target:
                    if not worker.running:
                        raise RuntimeError("Worker stopped before the entire finite workload completed")
                    time.sleep(worker.poll_interval)
            metrics.deliver([gid for gid, _ in selected], time.perf_counter() - started, before, worker.queue_size())
            delivered += len(selected)
        if source.remaining or worker.queue_size():
            raise RuntimeError("Finite workload has unadmitted or unconsumed groups")
    finally:
        try:
            worker.pause(drain=True)
        finally:
            source.native.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baseline", "fully_async"), required=True)
    for name in ("dataset", "model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--endpoint", required=True, help="Existing HTTP SGLang/router origin, without /v1")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--n-samples-per-prompt", type=int, default=1)
    parser.add_argument("--group-prefetch-factor", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--native-args", type=Path, help="JSON object of native rollout/hook argument overrides")
    options = parser.parse_args(argv)
    if (
        min(
            options.batch_size,
            options.concurrency,
            options.n_samples_per_prompt,
            options.group_prefetch_factor,
            options.max_new_tokens,
        )
        < 1
    ):
        parser.error("Batch size, concurrency, sample count, prefetch factor and token budget must be positive")
    return options


def build_native_args(options):
    endpoint = urlsplit(options.endpoint)
    if (
        endpoint.scheme != "http"
        or not endpoint.hostname
        or endpoint.path not in ("", "/")
        or endpoint.query
        or endpoint.fragment
        or endpoint.username
        or endpoint.password
    ):
        raise ValueError("Use an existing HTTP SGLang origin such as http://127.0.0.1:30000")
    if not options.model.is_dir():
        raise ValueError("--model must be an existing local model/tokenizer directory")
    values = dict(
        input_key="prompt",
        label_key="label",
        metadata_key="metadata",
        tool_key=None,
        apply_chat_template=True,
        apply_chat_template_kwargs={},
        multimodal_keys=None,
        dump_details=None,
        rollout_temperature=0.0,
        rollout_top_p=1.0,
        rollout_top_k=-1,
        rollout_seed=42,
        rollout_stop=None,
        rollout_stop_token_ids=None,
        rollout_skip_special_tokens=True,
        sglang_dp_size=1,
        custom_generate_function_path=None,
        custom_rm_path=None,
        rm_type="f1",
        group_rm=False,
        ci_test=False,
        mask_offpolicy_in_partial_rollout=False,
        use_rollout_routing_replay=False,
    )
    if options.native_args:
        values.update(json.loads(options.native_args.read_text()))
    values.update(
        hf_checkpoint=str(options.model.resolve()),
        prompt_data=str(options.dataset.resolve()),
        rollout_global_dataset=True,
        rollout_shuffle=False,
        rollout_max_prompt_len=None,
        partial_rollout=False,
        rollout_batch_size=options.batch_size,
        n_samples_per_prompt=options.n_samples_per_prompt,
        fully_async_group_prefetch_factor=options.group_prefetch_factor,
        rollout_max_response_len=options.max_new_tokens,
        sglang_server_concurrency=options.concurrency,
        sglang_router_ip=f"[{endpoint.hostname}]" if ":" in endpoint.hostname else endpoint.hostname,
        sglang_router_port=endpoint.port or 80,
        rollout_num_engines=1,
        use_distributed_post=False,
    )
    return argparse.Namespace(**values)


def main(argv=None):
    options = parse_args(argv)
    args = build_native_args(options)
    if options.output.exists():
        raise ValueError("Choose a new --output path to preserve previous measurements")
    raw = options.dataset.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slime"))
    from slime.rollout.data_source import RolloutDataSource
    from slime.rollout.sglang_rollout import GenerateState
    from slime.utils import http_utils

    state = GenerateState(args)
    native = RolloutDataSource(args)
    workload = []
    for sample in native.dataset.samples:
        identity = sample.metadata.get("benchmark_id")
        bucket = sample.metadata.get("benchmark_bucket")
        if not isinstance(identity, str) or not identity or not isinstance(bucket, str) or not bucket:
            raise ValueError("Each row needs nonempty metadata.benchmark_id and metadata.benchmark_bucket strings")
        ids = state.tokenizer.encode(sample.prompt, add_special_tokens=False)
        workload.append(
            dict(
                id=identity,
                bucket=bucket,
                prompt_sha256=digest(sample.prompt),
                prompt_token_ids_sha256=digest(ids),
                prompt_tokens=len(ids),
            )
        )
    if len(workload) != len(rows):
        raise ValueError("Dataset loading changed the fixed workload size")
    http_utils.init_http_client(args)

    async def close_http():
        await http_utils._http_client.aclose()

    metrics = Metrics(workload)
    source = FiniteSource(native, metrics)
    if options.mode == "baseline":

        async def run_baseline():
            try:
                await baseline(args, source, metrics, state)
            finally:
                native.close()
                await close_http()

        asyncio.run(run_baseline())
    else:
        fully_async(args, source, metrics, close_http)
    report = metrics.report()
    if not report["conserved"]:
        raise RuntimeError("Dataset group identity conservation failed")
    report.update(mode=options.mode, dataset_sha256=hashlib.sha256(raw).hexdigest(), native_args=vars(args))
    with options.output.open("x") as output:
        json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    print(
        json.dumps({key: report[key] for key in ("mode", "rollout_wall_seconds", "complete_groups", "response_tokens")})
    )


if __name__ == "__main__":
    main()
