"""Standardized Terminal-Bench Lite runner (native Docker ReAct loop, Harbor CLI, or dry-run)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from evals.backends import ModelBackend
from evals.prepare_benchmarks import (
    BENCHMARKS_DIR,
    EVAL_DIR,
    MANIFEST_PATH,
    fetch_terminal_bench_task_dirs,
    sha256_file,
)
from evals.scoring import summarize_binary_items

TB_SYSTEM_PROMPT = (
    "You are an autonomous Linux terminal engineer solving a task inside a Docker container.\n"
    "At each turn, output ONE shell command wrapped in a ```bash ... ``` fenced block to inspect "
    "or modify the container. After each command you will see its stdout, stderr, and exit code.\n"
    "When the task is completely finished and verified, reply with the single line: DONE"
)

_BASH_BLOCK_RE = re.compile(r"```(?:bash|sh)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def load_terminal_bench_tasks() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    info = manifest["benchmarks"]["terminal_bench_lite"]
    path = EVAL_DIR / info["file"]
    actual_sha = sha256_file(path)
    if actual_sha != info["sha256"]:
        raise ValueError(f"Checksum mismatch for {path}: expected {info['sha256']}, got {actual_sha}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["tasks"], {
        "dataset_key": "terminal_bench_lite",
        "sha256": actual_sha,
        "source_repo": info["source_repo"],
        "source_revision": info["source_revision"],
    }


def extract_bash_command(text: str) -> str | None:
    m = _BASH_BLOCK_RE.search(text or "")
    if m:
        cmd = m.group(1).strip()
        return cmd if cmd else None
    return None


def _run_cmd(cmd: list[str], *, timeout: int = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def _parse_docker_image(task: dict[str, Any]) -> str | None:
    toml_txt = str(task.get("task_toml", ""))
    m = re.search(r'^\s*docker_image\s*=\s*"([^"]+)"', toml_txt, re.MULTILINE)
    return m.group(1).strip() if m else None


def _run_single_task_docker(
    backend: ModelBackend,
    task: dict[str, Any],
    task_dir: Path,
    *,
    max_turns: int = 12,
    max_new_tokens: int = 768,
    temperature: float = 0.0,
) -> dict[str, Any]:
    tid = task["id"]
    timeout_sec = int(task.get("timeout_sec", 300))
    prebuilt_image = _parse_docker_image(task)
    image_tag = prebuilt_image or f"selfedit-tb-{tid}:pinned"
    container_name = f"selfedit-tb-{tid}-{uuid.uuid4().hex[:8]}"
    t0 = time.perf_counter()

    if prebuilt_image:
        inspect = _run_cmd(["docker", "image", "inspect", prebuilt_image], timeout=30)
        if inspect.returncode != 0:
            pull = _run_cmd(["docker", "pull", "-q", prebuilt_image], timeout=max(timeout_sec, 600))
            if pull.returncode != 0:
                prebuilt_image = None
                image_tag = f"selfedit-tb-{tid}:pinned"

    if not prebuilt_image:
        build = _run_cmd(
            ["docker", "build", "-q", "-t", image_tag, str(task_dir / "environment")],
            timeout=max(timeout_sec, 600),
        )
        if build.returncode != 0:
            return {
                "id": tid,
                "difficulty": task["difficulty"],
                "category": task["category"],
                "correct": False,
                "parsed": False,
                "status": "docker_build_failed",
                "error": (build.stderr or build.stdout)[-800:],
                "turns": 0,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            }

    trace: list[dict[str, Any]] = []
    try:
        start = _run_cmd(
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "--name",
                container_name,
                "--memory",
                "4g",
                "--cpus",
                "2",
                image_tag,
                "sleep",
                str(timeout_sec + 120),
            ],
            timeout=60,
        )
        if start.returncode != 0:
            raise RuntimeError(f"docker run failed: {start.stderr}")

        messages: list[dict[str, str]] = [
            {"role": "system", "content": TB_SYSTEM_PROMPT},
            {"role": "user", "content": f"Task ({tid}):\n\n{task['instruction']}"},
        ]

        for turn in range(1, max_turns + 1):
            gen = backend.chat(messages, max_new_tokens=max_new_tokens, temperature=temperature)
            reply = gen.text.strip()
            messages.append({"role": "assistant", "content": reply})

            cmd = extract_bash_command(reply)
            if reply.splitlines()[-1].strip().upper() == "DONE" and cmd is None:
                trace.append({"turn": turn, "action": "DONE", "reply": reply[:500]})
                break

            if cmd is None:
                trace.append({"turn": turn, "action": "no_command", "reply": reply[:500]})
                messages.append(
                    {
                        "role": "user",
                        "content": "No ```bash``` command detected. Emit one ```bash``` command block or `DONE`.",
                    }
                )
                continue

            exec_res = _run_cmd(
                ["docker", "exec", container_name, "bash", "-lc", cmd],
                timeout=min(120, timeout_sec),
            )
            obs = (
                f"exit_code={exec_res.returncode}\n"
                f"stdout:\n{exec_res.stdout[-3000:]}\n"
                f"stderr:\n{exec_res.stderr[-1500:]}"
            )
            trace.append({"turn": turn, "command": cmd, "exit_code": exec_res.returncode})
            messages.append({"role": "user", "content": obs})

        # Copy official tests/ directory and run Terminal-Bench 2.0 verifier script
        _run_cmd(["docker", "exec", container_name, "mkdir", "-p", "/tests", "/logs/verifier"], timeout=30)
        _run_cmd(["docker", "cp", f"{task_dir / 'tests'}/.", f"{container_name}:/tests/"], timeout=30)
        verify = _run_cmd(
            ["docker", "exec", container_name, "bash", "/tests/test.sh"],
            timeout=min(240, timeout_sec),
        )
        reward_read = _run_cmd(
            ["docker", "exec", container_name, "cat", "/logs/verifier/reward.txt"],
            timeout=15,
        )
        reward_str = reward_read.stdout.strip()
        passed = reward_str == "1" or (reward_read.returncode != 0 and verify.returncode == 0)

        return {
            "id": tid,
            "difficulty": task["difficulty"],
            "category": task["category"],
            "correct": passed,
            "parsed": True,
            "reward": 1 if passed else 0,
            "verifier_exit_code": verify.returncode,
            "verifier_tail": (verify.stdout + "\n" + verify.stderr)[-1200:],
            "turns": len(trace),
            "trace": trace,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }
    finally:
        _run_cmd(["docker", "rm", "-f", container_name], timeout=30)


def build_harbor_command(tasks_dir: Path, *, model: str, agent: str = "terminus-2", n_concurrent: int = 2) -> list[str]:
    return [
        "harbor",
        "run",
        "-p",
        str(tasks_dir),
        "--agent",
        agent,
        "--model",
        model,
        "--n-concurrent",
        str(n_concurrent),
    ]


def run_terminal_bench(
    backend: ModelBackend,
    *,
    tb_runner: str = "docker",
    limit: int | None = None,
    task_ids: list[str] | None = None,
    max_turns: int = 12,
    max_new_tokens: int = 768,
    temperature: float = 0.0,
) -> dict[str, Any]:
    tasks, ds_meta = load_terminal_bench_tasks()
    if task_ids:
        wanted = set(task_ids)
        tasks = [t for t in tasks if t["id"] in wanted]
    if limit is not None and limit > 0:
        tasks = tasks[:limit]

    if tb_runner == "dry-run":
        items = [
            {
                "id": t["id"],
                "difficulty": t["difficulty"],
                "category": t["category"],
                "correct": False,
                "parsed": True,
                "status": "dry_run",
                "instruction_sha256": t["instruction_sha256"],
                "elapsed_sec": 0.0,
            }
            for t in tasks
        ]
        return {
            "benchmark": "terminal-bench",
            "preset": "lite",
            "runner": "dry-run",
            "dataset": ds_meta,
            "harbor_command_example": " ".join(
                build_harbor_command(
                    BENCHMARKS_DIR / "terminal_bench_lite_tasks",
                    model=str(backend.metadata().get("model", "openai/local-model")),
                )
            ),
            "summary": summarize_binary_items(items),
            "items": items,
        }

    tasks_dir = fetch_terminal_bench_task_dirs(task_ids=[t["id"] for t in tasks])

    if tb_runner == "harbor":
        if shutil.which("harbor") is None:
            raise RuntimeError(
                "Harbor CLI not found on PATH. Install with `uv tool install harbor` or use `--tb-runner docker`."
            )
        cmd = build_harbor_command(
            tasks_dir,
            model=str(backend.metadata().get("model", "openai/local-model")),
        )
        t0 = time.perf_counter()
        proc = _run_cmd(cmd, timeout=3600)
        return {
            "benchmark": "terminal-bench",
            "preset": "lite",
            "runner": "harbor",
            "dataset": ds_meta,
            "command": cmd,
            "returncode": proc.returncode,
            "stdout_tail": proc.stdout[-2000:],
            "stderr_tail": proc.stderr[-2000:],
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "summary": {"n": len(tasks), "correct": 0, "accuracy": 0.0},
            "items": [],
        }

    if tb_runner == "docker":
        if shutil.which("docker") is None:
            raise RuntimeError("Docker CLI not found on PATH; cannot run `--tb-runner docker`.")
        results = [
            _run_single_task_docker(
                backend,
                t,
                tasks_dir / t["id"],
                max_turns=max_turns,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            for t in tasks
        ]
        return {
            "benchmark": "terminal-bench",
            "preset": "lite",
            "runner": "docker",
            "dataset": ds_meta,
            "summary": summarize_binary_items(results),
            "items": results,
        }

    raise ValueError(f"Unsupported --tb-runner: {tb_runner}")
