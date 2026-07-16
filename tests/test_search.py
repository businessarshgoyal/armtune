"""Search tests use a synthetic performance model so nothing has to compile."""

from armtune.models import DEFAULT_MODEL
from armtune.search import SearchSpec, Tuner, pareto_front
from armtune.space import BenchResult, RunConfig, Workload
from armtune.system import CpuInfo

QUANT_SIZE_MB = {"F16": 1000.0, "Q8_0": 530.0, "Q4_K_M": 380.0, "Q4_0": 300.0}
# Smaller weights decode faster because CPU inference is memory bound.
QUANT_SPEED = {"F16": 20.0, "Q8_0": 35.0, "Q4_K_M": 45.0, "Q4_0": 55.0}


def synthetic_result(cfg: RunConfig, cores: int) -> BenchResult:
    tg = QUANT_SPEED[cfg.quant]
    if cfg.build == "arm":
        tg *= 1.8  # dotprod / i8mm / KleidiAI win
    # Threads help but with diminishing returns and a penalty past the core count.
    t = cfg.threads or cores
    tg *= min(t, cores) / cores
    if t > cores:
        tg *= 0.7
    if cfg.flash_attn:
        tg *= 1.05
    return BenchResult(
        config=cfg,
        pp_tps=tg * 6,
        tg_tps=tg,
        model_size_bytes=int(QUANT_SIZE_MB[cfg.quant] * 1024 * 1024),
        model_params=500_000_000,
        build_commit="test",
        backend="CPU",
        ok=True,
    )


class FakeTuner(Tuner):
    def _bench(self, spec, cfg):
        key = cfg.key()
        if key in self._cache:
            return self._cache[key]
        result = synthetic_result(cfg, self.cpu.cores)
        self._cache[key] = result
        self.trials.append(result)
        if self.on_result:
            self.on_result(result)
        return result


def _cpu(cores=8):
    return CpuInfo(arch="aarch64", is_arm=True, cores=cores, model="Test Neoverse",
                   features={"neon", "dotprod", "i8mm"})


def test_tuner_picks_arm_build_and_small_quant():
    tuner = FakeTuner(None, None, _cpu(), objective="latency", workload=Workload(reps=1))
    report = tuner.run(DEFAULT_MODEL, SearchSpec())
    assert report.best.config.build == "arm"
    assert report.best.config.quant == "Q4_0"
    assert report.speedup_vs_baseline() > 1.0
    assert report.size_reduction() > 0.5
    assert report.build_speedup() > 1.0


def test_quick_space_is_smaller():
    tuner = FakeTuner(None, None, _cpu(), objective="latency", workload=Workload(reps=1))
    report = tuner.run(DEFAULT_MODEL, SearchSpec.quick())
    # quick disables thread/fa/kv sweeps, so far fewer trials than the full run.
    assert len(report.trials) <= 6


def test_throughput_tuner_compares_configs_using_the_workload():
    prompt_fast = BenchResult(config=RunConfig(), pp_tps=300.0, tg_tps=30.0)
    decode_fast = BenchResult(config=RunConfig(), pp_tps=100.0, tg_tps=60.0)

    prompt_tuner = FakeTuner(
        None,
        None,
        _cpu(),
        objective="throughput",
        workload=Workload(n_prompt=1024, n_gen=32),
    )
    decode_tuner = FakeTuner(
        None,
        None,
        _cpu(),
        objective="throughput",
        workload=Workload(n_prompt=32, n_gen=1024),
    )

    assert prompt_tuner._better(prompt_fast, decode_fast) is prompt_fast
    assert decode_tuner._better(prompt_fast, decode_fast) is decode_fast


def test_pareto_front_is_monotonic():
    tuner = FakeTuner(None, None, _cpu(), objective="latency", workload=Workload(reps=1))
    report = tuner.run(DEFAULT_MODEL, SearchSpec())
    front = pareto_front(report.trials)
    assert front
    sizes = [t.model_size_bytes for t in front]
    assert sizes == sorted(sizes)
    # No point on the front may strictly dominate another (smaller and faster).
    for a in front:
        for b in front:
            if a is b:
                continue
            strictly_dominates = (
                a.model_size_bytes <= b.model_size_bytes
                and a.tg_tps >= b.tg_tps
                and (a.model_size_bytes < b.model_size_bytes or a.tg_tps > b.tg_tps)
            )
            assert not strictly_dominates
