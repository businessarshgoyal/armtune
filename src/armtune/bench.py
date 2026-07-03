"""Run llama-bench for a config and turn its JSON into a BenchResult.

llama-bench already knows how to warm up, repeat and average, and it emits one
JSON object per test. We give it a prompt-processing test and a generation test
in the same invocation and split the two rows apart afterwards.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .llamacpp import LlamaCpp
from .space import BenchResult, RunConfig, Workload
from .system import CpuInfo


def _build_command(bench_bin: Path, model: Path, cfg: RunConfig, work: Workload) -> list[str]:
    threads = cfg.threads if cfg.threads > 0 else 0
    cmd = [
        str(bench_bin),
        "-m", str(model),
        "-p", str(work.n_prompt),
        "-n", str(work.n_gen),
        "-r", str(work.reps),
        "-b", str(cfg.n_batch),
        "-ctk", cfg.cache_type_k,
        "-ctv", cfg.cache_type_v,
        "-fa", "on" if cfg.flash_attn else "off",
        "-o", "json",
    ]
    if threads > 0:
        cmd += ["-t", str(threads)]
    return cmd


def _rows_from_output(stdout: str) -> list[dict]:
    stdout = stdout.strip()
    if not stdout:
        return []
    data = json.loads(stdout)
    if isinstance(data, dict):
        return [data]
    return list(data)


def run_bench(
    llama: LlamaCpp,
    cpu: CpuInfo,
    model: Path,
    cfg: RunConfig,
    work: Workload,
    timeout: int = 3600,
) -> BenchResult:
    bench_bin = llama.bench_bin(cfg.build)
    if not bench_bin.exists():
        llama.build(cfg.build)

    effective = cfg
    if cfg.threads <= 0:
        effective = RunConfig(**{**cfg.to_dict(), "threads": cpu.cores})

    cmd = _build_command(bench_bin, model, effective, work)
    print(f"  bench: {effective.describe()}", flush=True)
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return BenchResult(config=effective, ok=False, error="timeout")

    if proc.returncode != 0:
        tail = proc.stderr.strip().splitlines()[-3:]
        return BenchResult(config=effective, ok=False, error="; ".join(tail) or "llama-bench failed")

    try:
        rows = _rows_from_output(proc.stdout)
    except json.JSONDecodeError as exc:
        return BenchResult(config=effective, ok=False, error=f"bad json: {exc}")

    return _assemble(effective, rows)


def _assemble(cfg: RunConfig, rows: list[dict]) -> BenchResult:
    result = BenchResult(config=cfg)
    if not rows:
        result.ok = False
        result.error = "no rows in output"
        return result

    for row in rows:
        n_prompt = int(row.get("n_prompt", 0))
        n_gen = int(row.get("n_gen", 0))
        avg = float(row.get("avg_ts", 0.0))
        std = float(row.get("stddev_ts", 0.0))
        if n_prompt > 0 and n_gen == 0:
            result.pp_tps = avg
            result.pp_stddev = std
        elif n_gen > 0 and n_prompt == 0:
            result.tg_tps = avg
            result.tg_stddev = std
        result.model_size_bytes = int(row.get("model_size", result.model_size_bytes))
        result.model_params = int(row.get("model_n_params", result.model_params))
        result.build_commit = str(row.get("build_commit", result.build_commit))
        result.backend = str(row.get("backend", row.get("backends", result.backend)))

    if result.pp_tps == 0.0 and result.tg_tps == 0.0:
        result.ok = False
        result.error = "no throughput parsed"
    return result
