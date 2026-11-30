"""Start only experiment-owned inference services; never use tmux or global stops."""

import argparse
import json
import os
import socket
import subprocess
from pathlib import Path

import psutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    root = Path(config["artifact_root"])
    (root / "bootstrap").mkdir(parents=True, exist_ok=True)
    owned = []
    for service in config["services"]:
        if service.get("replicated_kv_lora_fix"):
            site = subprocess.check_output(
                [config["python"], "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                text=True,
            ).strip()
            subprocess.run([
                config["python"], str(Path(__file__).with_name("patch_sglang_lora.py")),
                "--site-packages", site,
            ], check=True)
        label, port, devices, lora = (
            service[key] for key in ("label", "port", "devices", "lora")
        )
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(
                    f"port {port} already occupied; inspect before reuse"
                )
        command = [
            config["python"],
            "-m",
            "sglang.launch_server",
            "--model-path",
            config["model_path"],
            "--served-model-name",
            "Qwen3-30B-A3B",
            "--host",
            "0.0.0.0",
            "--port",
            str(port),
            "--tp-size",
            str(service.get("tensor_parallel_size", 4)),
            "--dtype",
            "bfloat16",
            "--context-length",
            "73728",
            "--mem-fraction-static",
            str(service.get("mem_fraction_static", 0.85)),
            "--max-running-requests",
            str(service.get("max_running_requests", 32)),
            "--chunked-prefill-size",
            "4096",
            "--cuda-graph-max-bs",
            "32",
            "--attention-backend",
            "flashinfer",
            "--moe-runner-backend",
            "triton",
            "--tool-call-parser",
            "qwen25",
            "--reasoning-parser",
            "qwen3",
        ]
        if service.get("max_total_tokens"):
            command += ["--max-total-tokens", str(service["max_total_tokens"])]
        for option in ("disable_cuda_graph", "disable_overlap_schedule"):
            if service.get(option):
                command.append("--" + option.replace("_", "-"))
        if lora:
            command += [
                "--enable-lora",
                "--max-lora-rank",
                "16",
                "--lora-target-modules",
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "--lora-backend",
                "triton",
                "--max-loras-per-batch",
                "4",
                "--max-loaded-loras",
                "16",
            ]
        environment = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=devices,
            NCCL_DEBUG="WARN",
            HF_HUB_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
        )
        bypass = [
            os.environ.get("NO_PROXY", ""),
            "127.0.0.1",
            "localhost",
            *config.get("no_proxy", []),
        ]
        environment["NO_PROXY"] = environment["no_proxy"] = ",".join(
            filter(None, bypass)
        )
        with (root / "bootstrap" / f"{label}-server.log").open("a") as log:
            process = subprocess.Popen(
                command,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        owned.append(
            {
                "label": label,
                "pid": process.pid,
                "created": psutil.Process(process.pid).create_time(),
                "port": port,
                "gpus": devices,
                "command": command,
            }
        )
    (root / config.get("pid_filename", "service-pids.json")).write_text(json.dumps(owned, indent=2))
    print(json.dumps(owned, indent=2))


if __name__ == "__main__":
    main()
