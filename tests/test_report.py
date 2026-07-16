import json

from armtune.models import DEFAULT_MODEL
from armtune.report import build_summary, write_json, write_lockfile, write_markdown
from armtune.search import TuneReport
from armtune.space import BenchResult, RunConfig, Workload
from armtune.system import CpuInfo


def _report():
    cpu = CpuInfo(arch="aarch64", is_arm=True, cores=4, model="Neoverse V2",
                  features={"neon", "dotprod", "i8mm"})
    baseline = BenchResult(config=RunConfig(build="portable", quant="F16", threads=4),
                           pp_tps=60, tg_tps=20, model_size_bytes=1000 * 1024 * 1024,
                           model_params=500_000_000, build_commit="abc", backend="CPU")
    best = BenchResult(config=RunConfig(build="arm", quant="Q4_0", threads=4),
                       pp_tps=300, tg_tps=90, model_size_bytes=300 * 1024 * 1024,
                       model_params=500_000_000, build_commit="abc", backend="CPU")
    portable = BenchResult(config=RunConfig(build="portable", quant="Q4_0", threads=4),
                           pp_tps=150, tg_tps=50, model_size_bytes=300 * 1024 * 1024)
    return TuneReport(
        model=DEFAULT_MODEL, objective="latency", workload=Workload(reps=1), cpu=cpu,
        baseline=baseline, best=best, trials=[baseline, best, portable],
        build_pair={"portable": portable, "arm": best},
    )


def test_build_summary_headline():
    summary = build_summary(_report())
    assert summary["headline"]["decode_speedup_x"] == 4.5
    assert summary["headline"]["size_reduction_pct"] == 70.0
    assert summary["headline"]["arm_build_speedup_x"] == 1.8
    assert summary["host"]["arch"] == "aarch64"
    assert summary["best"]["workload_tps"] == 204.545


def test_write_json_and_lock(tmp_path):
    report = _report()
    js = write_json(report, tmp_path)
    lock = write_lockfile(report, tmp_path)
    data = json.loads(js.read_text())
    assert data["best"]["config"]["quant"] == "Q4_0"
    lock_data = json.loads(lock.read_text())
    assert lock_data["quant"] == "Q4_0"
    assert "llama-cli" in lock_data["llama_run_command"]


def test_markdown_has_sections_and_no_em_dash(tmp_path):
    md = write_markdown(_report(), tmp_path, charts=[])
    text = md.read_text()
    assert "# armtune report" in text
    assert "Headline" in text
    assert "Before and after" in text
    assert "Pareto front" in text
    assert "workload tok/s" in text
    # The whole project avoids em dashes on purpose.
    assert "\u2014" not in text
