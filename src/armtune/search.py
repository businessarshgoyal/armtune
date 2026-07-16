"""The auto-tuner.

A full grid over build x quant x threads x flash-attn x kv-cache x batch is far
too many benchmarks to run, and most of those knobs are close to independent in
practice. So armtune walks the space one stage at a time (coordinate descent):
fix everything, find the best value for one knob, lock it in, move to the next.
That gets us a very good config in a handful of benchmarks instead of hundreds.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from .bench import run_bench
from .llamacpp import LlamaCpp
from .models import ModelSpec, ModelStore
from .space import (
    BenchResult,
    RunConfig,
    Workload,
    default_thread_choices,
)
from .system import CpuInfo


@dataclass
class SearchSpec:
    """Which knobs to explore. Trimming these is how --quick works."""

    builds: tuple[str, ...] = ("portable", "arm")
    quants: tuple[str, ...] = ("F16", "Q8_0", "Q4_K_M", "Q4_0")
    tune_threads: bool = True
    tune_flash_attn: bool = True
    tune_kv_cache: bool = True

    @classmethod
    def quick(cls) -> SearchSpec:
        return cls(
            builds=("portable", "arm"),
            quants=("Q8_0", "Q4_0"),
            tune_threads=False,
            tune_flash_attn=False,
            tune_kv_cache=False,
        )


@dataclass
class TuneReport:
    model: ModelSpec
    objective: str
    workload: Workload
    cpu: CpuInfo
    baseline: BenchResult
    best: BenchResult
    trials: list[BenchResult] = field(default_factory=list)
    # portable vs arm at a matched quant, so the Arm build win is isolated.
    build_pair: dict[str, BenchResult] = field(default_factory=dict)

    def speedup_vs_baseline(self) -> float:
        if self.baseline.tg_tps <= 0:
            return 0.0
        return self.best.tg_tps / self.baseline.tg_tps

    def size_reduction(self) -> float:
        if self.baseline.model_size_bytes <= 0:
            return 0.0
        return 1.0 - (self.best.model_size_bytes / self.baseline.model_size_bytes)

    def build_speedup(self) -> float:
        p = self.build_pair.get("portable")
        a = self.build_pair.get("arm")
        if not p or not a or p.tg_tps <= 0:
            return 0.0
        return a.tg_tps / p.tg_tps


class Tuner:
    def __init__(
        self,
        llama: LlamaCpp,
        store: ModelStore,
        cpu: CpuInfo,
        objective: str = "latency",
        workload: Workload | None = None,
        on_result: Callable[[BenchResult], None] | None = None,
    ):
        self.llama = llama
        self.store = store
        self.cpu = cpu
        self.objective = objective
        self.workload = workload or Workload()
        self.on_result = on_result
        self._cache: dict[tuple, BenchResult] = {}
        self.trials: list[BenchResult] = []

    def _bench(self, spec: ModelSpec, cfg: RunConfig) -> BenchResult:
        key = cfg.key()
        if key in self._cache:
            return self._cache[key]
        model_path = self.store.variant_gguf(spec, cfg.quant, build_variant=cfg.build)
        result = run_bench(self.llama, self.cpu, model_path, cfg, self.workload)
        self._cache[key] = result
        self.trials.append(result)
        if self.on_result:
            self.on_result(result)
        return result

    def _better(self, a: BenchResult, b: BenchResult) -> BenchResult:
        a_score = a.score(self.objective, self.workload)
        b_score = b.score(self.objective, self.workload)
        return a if a_score >= b_score else b

    def run(self, spec: ModelSpec, space: SearchSpec) -> TuneReport:
        cores = self.cpu.cores

        # Baseline: what you get with no tuning at all. Plain build, unquantized
        # weights, default thread count. This is the "before" picture.
        baseline_cfg = RunConfig(
            build="portable",
            quant="F16" if "F16" in space.quants else space.quants[0],
            threads=cores,
        )
        baseline = self._bench(spec, baseline_cfg)

        # Stage 1: pick the build variant at a matched quant so we can report
        # the Arm build win on its own.
        match_quant = "Q4_0" if "Q4_0" in space.quants else space.quants[-1]
        build_results: dict[str, BenchResult] = {}
        for build in space.builds:
            cfg = RunConfig(build=build, quant=match_quant, threads=cores)
            build_results[build] = self._bench(spec, cfg)
        best_build = max(
            build_results,
            key=lambda b: build_results[b].score(self.objective, self.workload),
        )

        # Stage 2: quantization sweep on the winning build.
        best = build_results[best_build]
        for quant in space.quants:
            if quant == match_quant:
                continue
            cfg = RunConfig(build=best_build, quant=quant, threads=cores)
            best = self._better(best, self._bench(spec, cfg))

        # Stage 3: thread count.
        if space.tune_threads:
            for threads in default_thread_choices(cores):
                cfg = RunConfig(**{**best.config.to_dict(), "threads": threads})
                best = self._better(best, self._bench(spec, cfg))

        # Stage 4: flash attention.
        if space.tune_flash_attn:
            cfg = RunConfig(**{**best.config.to_dict(), "flash_attn": not best.config.flash_attn})
            best = self._better(best, self._bench(spec, cfg))

        # Stage 5: KV cache precision.
        if space.tune_kv_cache:
            cfg = RunConfig(**{
                **best.config.to_dict(),
                "cache_type_k": "q8_0",
                "cache_type_v": "q8_0",
            })
            best = self._better(best, self._bench(spec, cfg))

        return TuneReport(
            model=spec,
            objective=self.objective,
            workload=self.workload,
            cpu=self.cpu,
            baseline=baseline,
            best=best,
            trials=list(self.trials),
            build_pair=build_results,
        )


def pareto_front(trials: list[BenchResult]) -> list[BenchResult]:
    """Configs that are not beaten on both size and decode speed at once."""
    ok = [t for t in trials if t.ok and t.model_size_bytes > 0]
    front: list[BenchResult] = []
    seen: set[tuple[int, float]] = set()
    for cand in ok:
        dominated = False
        for other in ok:
            if other is cand:
                continue
            smaller = other.model_size_bytes <= cand.model_size_bytes
            faster = other.tg_tps >= cand.tg_tps
            strictly = (other.model_size_bytes < cand.model_size_bytes) or (other.tg_tps > cand.tg_tps)
            if smaller and faster and strictly:
                dominated = True
                break
        if not dominated:
            # Drop exact duplicates so the same (size, speed) point does not
            # show up twice just because an unrelated knob changed.
            fingerprint = (cand.model_size_bytes, round(cand.tg_tps, 3))
            if fingerprint not in seen:
                seen.add(fingerprint)
                front.append(cand)
    return sorted(front, key=lambda t: t.model_size_bytes)
