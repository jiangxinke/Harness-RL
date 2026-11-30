"""Plot an immutable read of live experiment telemetry without querying GPUs.

Example: python -m experiments.dcc_nba_finre_20261129.plot_utilization \
  --telemetry /tmp/run/results/gpu-telemetry.jsonl \
  --metrics /tmp/run/results/metrics.jsonl \
  --output-dir /tmp/run/results/figures

Devices are discovered from the telemetry stream by default, or selected via an
optional private ``--fleet-config`` JSON file with ``groups`` (mapping group
label to ``["host:gpu", ...]`` entries) and optional ``excluded_gpus``.
Board utilization includes all processes. Owned SM is the collector's verified
process pmon sum, can exceed 100%, and is never substituted for board utilization
or vice versa. A group mean exists only when every selected GPU has a value;
null stays missing. Step durations have their own axis because metrics have no
wall-clock timestamps. This produces descriptive observations, not a controlled
before/after speedup comparison. The self-contained HTML works without a server.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import math
import statistics
from collections import Counter
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

FIELDS = ("board_gpu_util_percent", "owned_sm_sum_percent")


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def utc(stamp):
    return datetime.fromtimestamp(stamp, UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _parse_device_spec(spec):
    if isinstance(spec, str) and ":" in spec:
        host, gpu = spec.rsplit(":", 1)
        return host, int(gpu)
    if isinstance(spec, (list, tuple)) and len(spec) == 2:
        return str(spec[0]), int(spec[1])
    raise ValueError(f"invalid device specifier: {spec!r}")


def resolve_fleet(samples, fleet_config=None):
    excluded = set()
    if fleet_config is not None:
        raw = json.loads(Path(fleet_config).read_text())
        excluded = {_parse_device_spec(item) for item in raw.get("excluded_gpus", ())}
        groups = {}
        ordered = []
        seen = set()
        for label, entries in raw.get("groups", {}).items():
            devices = tuple(_parse_device_spec(item) for item in entries)
            groups[label] = devices
            for device in devices:
                if device not in seen:
                    seen.add(device)
                    ordered.append(device)
        fleet = tuple(ordered)
        if not fleet:
            raise ValueError("fleet config selected no GPUs")
        if f"Fleet ({len(fleet)} GPUs)" not in groups and len(groups) > 1:
            groups[f"Fleet ({len(fleet)} GPUs)"] = fleet
        return fleet, groups, sorted(f"{host}:{gpu}" for host, gpu in excluded)

    discovered = sorted(
        {
            (host["host"], gpu["index"])
            for sample in samples
            for host in sample.get("hosts", [])
            for gpu in host.get("gpus", [])
        }
    )
    if not discovered:
        raise ValueError("telemetry has no observed GPUs")
    fleet = tuple(discovered)
    by_host = {}
    for host, gpu in fleet:
        by_host.setdefault(host, []).append((host, gpu))
    groups = {
        f"{host} ({len(devices)} GPUs)": tuple(devices)
        for host, devices in by_host.items()
    }
    groups[f"Fleet ({len(fleet)} GPUs)"] = fleet
    return fleet, groups, []


def read_snapshot(path):
    """An append-only producer may leave one unfinished final JSON line."""
    path = Path(path).resolve()
    payload = path.read_bytes()
    lines = payload.splitlines()
    rows = []
    skipped = 0
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1 or payload.endswith(b"\n"):
                raise ValueError(f"invalid JSON in {path}, line {index + 1}") from None
            skipped += 1
    return rows, {
        "path": str(path), "bytes_read": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "complete_rows": len(rows), "unfinished_final_lines_skipped": skipped,
    }


def build_series(rows, fleet_config=None):
    samples = sorted((row for row in rows if row.get("event") == "sample"),
                     key=lambda row: row["timestamp_unix"])
    if not samples:
        raise ValueError("telemetry has no sample events")
    if any(row.get("schema_version") != 1 or not finite(row.get("timestamp_unix")) for row in samples):
        raise ValueError("unsupported telemetry schema or timestamp")
    timestamps = [row["timestamp_unix"] for row in samples]
    if len(set(timestamps)) != len(timestamps):
        raise ValueError("duplicate telemetry sample timestamps")
    fleet, group_map, excluded = resolve_fleet(samples, fleet_config=fleet_config)
    fleet_set = set(fleet)
    values = {field: {device: [] for device in fleet} for field in FIELDS}
    ignored = Counter()
    host_errors = Counter()
    for sample in samples:
        current = {}
        for host in sample.get("hosts", []):
            name = host["host"]
            host_errors[name] += len(host.get("errors", [])) + int(bool(host.get("error_type")))
            for gpu in host.get("gpus", []):
                device = name, gpu["index"]
                if device not in fleet_set:
                    ignored[f"{name}:{gpu['index']}"] += 1
                    continue
                if device in current:
                    raise ValueError("duplicate GPU identity in a telemetry sample")
                current[device] = gpu
        for field in FIELDS:
            for device in fleet:
                value = current.get(device, {}).get(field)
                if value is not None and (not finite(value) or value < 0):
                    raise ValueError(f"invalid {field} for {device}")
                if field == "board_gpu_util_percent" and value is not None and value > 100:
                    raise ValueError("board GPU utilization exceeds 100 percent")
                values[field][device].append(value)
    groups = {}
    summary = {}
    for name, devices in group_map.items():
        groups[name] = {}
        summary[name] = {"gpus": len(devices), "metrics": {}}
        for field in FIELDS:
            means = []
            for index in range(len(samples)):
                observed = [values[field][device][index] for device in devices]
                means.append(statistics.fmean(observed) if all(v is not None for v in observed) else None)
            groups[name][field] = means
            complete = [value for value in means if value is not None]
            summary[name]["metrics"][field] = {
                "complete_group_samples": len(complete),
                "missing_gpu_observations": sum(value is None for device in devices for value in values[field][device]),
                "sample_mean_percent": statistics.fmean(complete) if complete else None,
            }
    intervals = [right - left for left, right in pairwise(timestamps)]
    return timestamps, fleet, values, groups, {
        "sample_count": len(samples), "start_utc": utc(timestamps[0]), "end_utc": utc(timestamps[-1]),
        "start_unix": timestamps[0], "end_unix": timestamps[-1],
        "median_sampling_interval_seconds": statistics.median(intervals) if intervals else None,
        "selected_gpu_count": len(fleet), "excluded_gpus": excluded,
        "ignored_gpu_observations": dict(ignored), "host_error_observations": dict(host_errors),
        "trainer_alive_samples": dict(Counter(str(row.get("trainer", {}).get("alive")) for row in samples)),
        "groups": summary,
    }


def plot(telemetry, metrics, output_dir, fleet_config=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import numpy as np

    rows, telemetry_snapshot = read_snapshot(telemetry)
    timing_rows, metrics_snapshot = read_snapshot(metrics)
    stamps, fleet, values, groups, summary = build_series(rows, fleet_config=fleet_config)
    if not timing_rows or any(not finite(row.get("step")) for row in timing_rows):
        raise ValueError("metrics have no valid training steps")
    steps = [row["step"] for row in timing_rows]
    if len(set(steps)) != len(steps):
        raise ValueError("duplicate training metric steps")
    timing_rows.sort(key=lambda row: row["step"])
    steps.sort()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    dates = [datetime.fromtimestamp(stamp, UTC) for stamp in stamps]
    def numeric(seq):
        return [np.nan if value is None else value for value in seq]

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "savefig.facecolor": "white"})
    group_items = list(groups.items())
    ncols = 2 if len(group_items) > 1 else 1
    nrows = math.ceil(len(group_items) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, max(5.0, 4.75 * nrows)), sharex=True)
    flat_axes = list(np.ravel(axes))
    for axis, (name, data) in zip(flat_axes, group_items):
        axis.plot(dates, numeric(data[FIELDS[0]]), color="#1769aa", lw=1.6, marker=".", ms=3,
                  label="Board busy (all processes)")
        axis.plot(dates, numeric(data[FIELDS[1]]), color="#d46817", lw=1.5, linestyle="--", marker=".", ms=3,
                  label="Owned process SM sum (pmon)")
        counts = summary["groups"][name]["metrics"]
        axis.set_title(name, loc="left")
        axis.text(0.01, 0.96, f"Complete samples: board {counts[FIELDS[0]]['complete_group_samples']}/{len(stamps)}, "
                  f"SM {counts[FIELDS[1]]['complete_group_samples']}/{len(stamps)}",
                  transform=axis.transAxes, va="top", fontsize=9, color="#444444")
        observed = [v for field in FIELDS for v in data[field] if v is not None]
        axis.set_ylim(0, max(105, max(observed, default=100) * 1.12))
        axis.set_ylabel("Mean per GPU (%)")
        axis.grid(alpha=0.2)
        axis.legend(loc="lower left", fontsize=8)
        axis.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=7))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=UTC))
    for unused in flat_axes[len(group_items):]:
        unused.set_visible(False)
    for axis in flat_axes[max(0, len(group_items) - ncols):len(group_items)]:
        axis.set_xlabel("Collector timestamp (UTC)")
    fig.suptitle("Harness-RL async training: observed GPU utilization", fontsize=18, fontweight="bold", y=0.985)
    fig.text(0.5, 0.941, f"{summary['start_utc']} - {summary['end_utc']}  |  "
             f"{len(stamps)} samples  |  {len(fleet)} selected GPUs", ha="center", fontsize=11)
    fig.text(0.05, 0.025, "Missing SM stays missing; means require every GPU in the group. SM is a process sum, not board busy.\n"
             "Board and pmon probes have different sampling windows. Observational async run; no controlled before/after speedup claim.",
             fontsize=10, color="#444444")
    fig.tight_layout(rect=(0.02, 0.07, 0.99, 0.92), h_pad=2)
    curve = output_dir / "gpu-utilization.png"
    fig.savefig(curve, dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(16, max(5, 0.34 * len(fleet))))
    board = np.array([numeric(values[FIELDS[0]][device]) for device in fleet])
    numeric_dates = mdates.date2num(dates)
    if len(numeric_dates) > 1:
        middles = (numeric_dates[:-1] + numeric_dates[1:]) / 2
        edges = np.concatenate(([numeric_dates[0] - (middles[0] - numeric_dates[0])], middles,
                                [numeric_dates[-1] + (numeric_dates[-1] - middles[-1])]))
    else:
        edges = [numeric_dates[0] - 7.5 / 86400, numeric_dates[0] + 7.5 / 86400]
    mesh = axis.pcolormesh(edges, np.arange(len(fleet) + 1) - 0.5, np.ma.masked_invalid(board),
                           cmap="YlGnBu", vmin=0, vmax=100, shading="flat")
    axis.set_facecolor("#dddddd")
    axis.invert_yaxis()
    axis.set_yticks(range(len(fleet)), [f"{host} GPU {gpu}" for host, gpu in fleet], fontsize=8)
    for index in range(1, len(fleet)):
        if fleet[index][0] != fleet[index - 1][0]:
            axis.axhline(index - 0.5, color="white", lw=1.5)
    axis.xaxis_date()
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=UTC))
    axis.set_xlabel("Collector timestamp (UTC)")
    axis.set_title(f"Board GPU busy across {len(fleet)} selected GPUs | {len(stamps)} samples\n"
                   f"{summary['start_utc']} - {summary['end_utc']}", loc="left", pad=15)
    fig.colorbar(mesh, ax=axis, label="Board busy, all processes (%)", pad=0.015)
    fig.text(0.12, 0.015, "Grey means missing. This heatmap does not attribute board activity to owned processes.", fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    heatmap = output_dir / "gpu-utilization-heatmap.png"
    fig.savefig(heatmap, dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(14, 5))
    timing_fields = {"round_seconds": "Round wall time", "backward_seconds": "Backward/update",
                     "rollout_seconds": "Rollout duration", "rollout_wait_seconds": "Exposed rollout wait"}
    colors = ["#263238", "#1769aa", "#33966c", "#d46817"]
    for index, ((field, label), color) in enumerate(zip(timing_fields.items(), colors)):
        numbers = [row.get(field) for row in timing_rows]
        if any(value is not None and (not finite(value) or value < 0) for value in numbers):
            raise ValueError(f"invalid training timing {field}")
        axis.bar(np.arange(len(steps)) + (index - 1.5) * 0.2, numeric(numbers), width=0.19,
                 color=color, label=label)
    axis.set_xticks(range(len(steps)), steps)
    axis.set_xlabel("Recorded training step (metrics have no wall-clock timestamp)")
    axis.set_ylabel("Seconds")
    axis.set_title(f"Recorded step timings | {len(steps)} steps; overlapping durations are not additive", loc="left")
    axis.grid(axis="y", alpha=0.2)
    axis.legend(fontsize=9, ncol=2)
    fig.tight_layout()
    timing = output_dir / "training-step-timings.png"
    fig.savefig(timing, dpi=160)
    plt.close(fig)

    summary.update({"telemetry_snapshot": telemetry_snapshot, "metrics_snapshot": metrics_snapshot,
                    "training_steps": steps, "fully_async_steps": sum(row.get("fully_async") is True for row in timing_rows),
                    "aggregation": "unweighted sample mean; complete selected-GPU groups only; null is never replaced",
                    "interpretation": "descriptive asynchronous-run telemetry, no controlled speedup comparison"})
    report_rows = []
    for group, group_summary in summary["groups"].items():
        fields = group_summary["metrics"]
        def fmt(value):
            return "缺失" if value is None else f"{value:.1f}%"

        report_rows.append("<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in (
            group, group_summary["gpus"], fmt(fields[FIELDS[0]]["sample_mean_percent"]),
            f"{fields[FIELDS[0]]['complete_group_samples']}/{len(stamps)}",
            fmt(fields[FIELDS[1]]["sample_mean_percent"]), f"{fields[FIELDS[1]]['complete_group_samples']}/{len(stamps)}")) + "</tr>")
    images = "".join(f'<img alt="{html.escape(path.stem)}" src="data:image/png;base64,'
                     + base64.b64encode(path.read_bytes()).decode() + '">' for path in (curve, heatmap, timing))
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Harness-RL GPU 利用率</title>
<style>body{{font:16px/1.65 system-ui,sans-serif;max-width:1450px;margin:32px auto;padding:0 20px;color:#20303d}}
img{{width:100%;height:auto;margin:22px 0;border:1px solid #ddd}}table{{border-collapse:collapse;width:100%}}
th,td{{text-align:left;padding:9px;border-bottom:1px solid #ddd}}code{{overflow-wrap:anywhere}}small{{color:#555}}</style>
<h1>Harness-RL 异步训练：实际 GPU 利用率</h1>
<p>采样窗口：{summary['start_utc']} 至 {summary['end_utc']}；共 {len(stamps)} 个样本，统计 {len(fleet)} 张卡。</p>
<p>蓝线是整卡 busy，包含卡上所有进程；橙色虚线是采集器验证归属的进程 pmon SM 之和。
SM 之和可能超过 100%，不是整卡联合忙碌率；两个探针的采样窗口也不同。
null 保留为缺失；只有组内所有卡都有值时才计算该组平均，表中的均值是完整样本的算术平均。
两列均值可能来自不同时间子集，不能直接比较；尤其不能把少量可用 SM 样本的均值当作全窗口的进程利用率。</p>
<table><thead><tr><th>分组</th><th>GPU 数</th><th>整卡均值</th><th>完整样本</th><th>进程 SM 均值</th><th>完整样本</th></tr></thead>
<tbody>{''.join(report_rows)}</tbody></table>
<p>训练时长图包含 metrics 中的 {len(steps)} 个 step。metrics 没有 wall-clock 时间戳，故单独按 step 展示，
不与利用率时间轴强行对齐；异步阶段时长有重叠，不能相加。本页是实际异步运行的描述性采样，不能据此声称受控的同步/异步加速倍数。</p>
{images}<p><small>此 HTML 已内嵌全部图片，可直接本地打开，无需服务或网络。数据读取一次形成快照，采集器继续写入原文件；重新运行绘图脚本可更新。</small></p>
<p><small>Telemetry: <code>{html.escape(str(telemetry_snapshot['path']))}</code><br>
SHA-256: <code>{telemetry_snapshot['sha256']}</code><br>
Metrics: <code>{html.escape(str(metrics_snapshot['path']))}</code><br>
SHA-256: <code>{metrics_snapshot['sha256']}</code></small></p></html>'''
    (output_dir / "gpu-utilization.html").write_text(page)
    (output_dir / "gpu-utilization.summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--telemetry", required=True, type=Path)
    parser.add_argument("--metrics", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--fleet-config", default=None, type=Path)
    args = parser.parse_args()
    summary = plot(args.telemetry, args.metrics, args.output_dir, fleet_config=args.fleet_config)
    print(json.dumps({key: summary[key] for key in ("sample_count", "start_utc", "end_utc", "selected_gpu_count", "training_steps")}, indent=2))
    print(str(args.output_dir.resolve() / "gpu-utilization.html"))


if __name__ == "__main__":
    main()
