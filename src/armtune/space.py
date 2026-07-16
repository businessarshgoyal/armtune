"""The knobs armtune turns, plus how a single benchmark run is described.

A "run" is one point in the search space: a build variant, a quantization, a
thread count and a handful of runtime flags. Benchmarking that run against a
fixed workload gives us the numbers the search compares.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

# Build variants. "portable" is the naive build most people get when they clone
# and run cmake without thinking about the target: plain armv8-a, no dotprod or
# i8mm, no KleidiAI. "arm" is what we would actually ship on Graviton/Ampere.
BUILD_VARIANTS = ("portable", "arm")

# Quantizations we know how to produce with llama-quantize and that make sense
# on CPU. Q4_0 is special on Arm: llama.cpp repacks it at load time into a
# layout the dotprod/i8mm kernels like.
QUANTS = ("F16", "Q8_0", "Q4_K_M", "Q4_0")

# KV cache element types worth trying. q8_0 roughly halves cache memory.
CACHE_TYPES = ("f16", "q8_0")


@dataclass(frozen=True)
class Workload:
    """What the model is asked to do while we time it."""

    n_prompt: int = 512      # prompt tokens, drives prefill (pp) throughput
    n_gen: int = 128         # generated tokens, drives decode (tg) throughput
    reps: int = 3            # repetitions llama-bench averages over

    def label(self) -> str:
        return f"pp{self.n_prompt}+tg{self.n_gen}"


@dataclass(frozen=True)
class RunConfig:
    """One fully specified configuration to benchmark."""

    build: str = "arm"
    quant: str = "Q4_0"
    threads: int = 0                 # 0 means "let armtune pick the core count"
    flash_attn: bool = False
    cache_type_k: str = "f16"
    cache_type_v: str = "f16"
    n_batch: int = 2048

    def key(self) -> tuple:
        return (
            self.build,
            self.quant,
            self.threads,
            self.flash_attn,
            self.cache_type_k,
            self.cache_type_v,
            self.n_batch,
        )

    def describe(self) -> str:
        fa = "on" if self.flash_attn else "off"
        return (
            f"{self.build}/{self.quant} t={self.threads} fa={fa} "
            f"kv={self.cache_type_k}/{self.cache_type_v} b={self.n_batch}"
        )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BenchResult:
    """Parsed numbers for one config, split into prefill and decode."""

    config: RunConfig
    pp_tps: float = 0.0          # prefill tokens/sec (higher is better)
    tg_tps: float = 0.0          # decode tokens/sec (higher is better)
    pp_stddev: float = 0.0
    tg_stddev: float = 0.0
    model_size_bytes: int = 0
    model_params: int = 0
    build_commit: str = ""
    backend: str = ""
    ok: bool = True
    error: str = ""

    @property
    def model_size_mb(self) -> float:
        return self.model_size_bytes / (1024 * 1024)

    def effective_tps(self, workload: Workload) -> float:
        """End-to-end token throughput for the measured workload."""
        total_tokens = workload.n_prompt + workload.n_gen
        if not self.ok or total_tokens <= 0:
            return 0.0

        elapsed = 0.0
        for tokens, rate in (
            (workload.n_prompt, self.pp_tps),
            (workload.n_gen, self.tg_tps),
        ):
            if tokens <= 0:
                continue
            if rate <= 0:
                return 0.0
            elapsed += tokens / rate
        return total_tokens / elapsed if elapsed > 0 else 0.0

    def score(self, objective: str, workload: Workload | None = None) -> float:
        """Single number the search maximizes for a given objective."""
        if not self.ok:
            return float("-inf")
        if objective == "latency":
            # Decode speed is what a chat user feels, so weight tg heavily.
            return self.tg_tps
        if objective == "throughput":
            return self.effective_tps(workload or Workload())
        if objective == "balanced":
            return 0.3 * self.pp_tps + 0.7 * self.tg_tps
        raise ValueError(f"unknown objective: {objective}")

    def summary_row(self) -> dict:
        return {
            "config": self.config.describe(),
            "pp_tps": round(self.pp_tps, 2),
            "tg_tps": round(self.tg_tps, 2),
            "size_mb": round(self.model_size_mb, 1),
            "ok": self.ok,
        }


OBJECTIVES = ("latency", "throughput", "balanced")


def default_thread_choices(cores: int) -> list[int]:
    """Thread counts worth trying on a machine with `cores` cores.

    Oversubscribing rarely helps for CPU inference, so we stay at or below the
    core count and always include a half-cores option because memory-bound
    decode sometimes peaks there.
    """
    choices = {cores}
    if cores >= 2:
        choices.add(max(1, cores // 2))
    if cores >= 4:
        choices.add(cores - 1)  # leave a core for the OS on smaller boxes
    return sorted(choices)
