"""Command line entry point for armtune."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .bench import run_bench
from .llamacpp import LlamaCpp, check_toolchain
from .models import DEFAULT_MODEL, ModelSpec, ModelStore
from .report import write_charts, write_json, write_lockfile, write_markdown
from .search import SearchSpec, Tuner
from .space import OBJECTIVES, RunConfig, Workload
from .system import detect_cpu


def _default_workdir() -> Path:
    return Path.home() / ".cache" / "armtune"


def _resolve_model(args: argparse.Namespace) -> ModelSpec:
    if args.base_gguf:
        if ":" not in args.base_gguf:
            raise SystemExit("--base-gguf must look like <hf-repo>:<file.gguf>")
        repo, _, file = args.base_gguf.partition(":")
        name = args.name or Path(file).stem
        return ModelSpec(name=name, repo=repo, base_file=file)
    return DEFAULT_MODEL


def _parse_workload(value: str, reps: int) -> Workload:
    if value:
        try:
            pp, tg = (int(x) for x in value.split(","))
        except ValueError:
            raise SystemExit("--workload must look like <n_prompt>,<n_gen>, e.g. 512,128") from None
        return Workload(n_prompt=pp, n_gen=tg, reps=reps)
    return Workload(reps=reps)


def cmd_info(args: argparse.Namespace) -> int:
    cpu = detect_cpu()
    print(f"armtune {__version__}")
    print(f"arch:      {cpu.arch} ({'Arm' if cpu.is_arm else 'not Arm'})")
    print(f"cpu:       {cpu.model}")
    print(f"cores:     {cpu.cores}")
    print(f"features:  {cpu.feature_summary}")
    missing = check_toolchain()
    if missing:
        print(f"missing build tools: {', '.join(missing)}")
    else:
        print("build tools: ok (git, cmake, compiler)")
    if not cpu.is_arm:
        print()
        print("Note: this host is not Arm. armtune will still run so you can")
        print("validate the pipeline, but the numbers only mean something on")
        print("an Arm64 machine. Push to CI to get real Graviton/Ampere results.")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    cpu = detect_cpu()
    llama = LlamaCpp(Path(args.work_dir), cpu)
    variants = ["portable", "arm"] if args.variant == "all" else [args.variant]
    for variant in variants:
        llama.build(variant)
    print("Build(s) ready.")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    cpu = detect_cpu()
    llama = LlamaCpp(Path(args.work_dir), cpu)
    store = ModelStore(Path(args.work_dir) / "models", llama)
    spec = _resolve_model(args)
    cfg = RunConfig(
        build=args.variant,
        quant=args.quant,
        threads=args.threads,
        flash_attn=args.flash_attn,
    )
    work = _parse_workload(args.workload, args.reps)
    model = store.variant_gguf(spec, cfg.quant, build_variant=cfg.build)
    result = run_bench(llama, cpu, model, cfg, work)
    if not result.ok:
        print(f"benchmark failed: {result.error}", file=sys.stderr)
        return 1
    print(
        f"prefill: {result.pp_tps:.1f} tok/s   decode: {result.tg_tps:.1f} tok/s   "
        f"workload: {result.effective_tps(work):.1f} tok/s   size: {result.model_size_mb:.1f} MB"
    )
    return 0


def cmd_tune(args: argparse.Namespace) -> int:
    missing = check_toolchain()
    if missing:
        print(f"Cannot build llama.cpp, missing: {', '.join(missing)}", file=sys.stderr)
        return 2

    cpu = detect_cpu()
    work_dir = Path(args.work_dir)
    llama = LlamaCpp(work_dir, cpu)
    store = ModelStore(work_dir / "models", llama)
    spec = _resolve_model(args)
    workload = _parse_workload(args.workload, args.reps)
    space = SearchSpec.quick() if args.quick else SearchSpec()

    print(f"Tuning {spec.name} for '{args.objective}' on {cpu.model} ({cpu.arch}, {cpu.cores} cores)")
    print(f"Search space: builds={space.builds} quants={space.quants} "
          f"threads={space.tune_threads} fa={space.tune_flash_attn} kv={space.tune_kv_cache}")
    print()

    def announce(result):
        if result.ok:
            print(f"    -> prefill {result.pp_tps:6.1f} tok/s   decode {result.tg_tps:6.1f} tok/s"
                  f"   ({result.model_size_mb:.0f} MB)", flush=True)
        else:
            print(f"    -> failed: {result.error}", flush=True)

    tuner = Tuner(llama, store, cpu, objective=args.objective, workload=workload, on_result=announce)
    report = tuner.run(spec, space)

    out_dir = Path(args.out)
    charts = [] if args.no_charts else write_charts(report, out_dir)
    md = write_markdown(report, out_dir, charts=charts)
    js = write_json(report, out_dir)
    lock = write_lockfile(report, out_dir)

    print()
    print("Done.")
    print(f"  best config:   {report.best.config.describe()}")
    print(f"  decode speedup vs baseline: {report.speedup_vs_baseline():.2f}x")
    print(f"  effective workload throughput: {report.best.effective_tps(workload):.1f} tok/s")
    print(f"  size reduction vs baseline: {100 * report.size_reduction():.0f}%")
    if report.build_speedup() > 0:
        print(f"  arm build vs portable build: {report.build_speedup():.2f}x")
    print()
    print(f"  report:   {md}")
    print(f"  results:  {js}")
    print(f"  lockfile: {lock}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="armtune",
        description="Auto-tune local LLM inference for Arm64 and prove the speedup.",
    )
    parser.add_argument("--version", action="version", version=f"armtune {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument("--work-dir", default=str(_default_workdir()),
                       help="where builds and downloaded models are cached")

    p_info = sub.add_parser("info", help="show detected CPU, Arm features and toolchain")
    p_info.set_defaults(func=cmd_info)

    p_build = sub.add_parser("build", help="build llama.cpp variants")
    add_common(p_build)
    p_build.add_argument("--variant", choices=["portable", "arm", "all"], default="all")
    p_build.set_defaults(func=cmd_build)

    p_tune = sub.add_parser("tune", help="run the full auto-tuning search")
    add_common(p_tune)
    p_tune.add_argument("--objective", choices=OBJECTIVES, default="latency")
    p_tune.add_argument("--base-gguf", default="",
                        help="override the model, as <hf-repo>:<file.gguf>")
    p_tune.add_argument("--name", default="", help="short name for a custom model")
    p_tune.add_argument("--workload", default="", help="<n_prompt>,<n_gen>, default 512,128")
    p_tune.add_argument("--reps", type=int, default=3, help="benchmark repetitions")
    p_tune.add_argument("--quick", action="store_true", help="smaller search, good for CI smoke runs")
    p_tune.add_argument("--out", default="results", help="output directory for artifacts")
    p_tune.add_argument("--no-charts", action="store_true", help="skip PNG charts")
    p_tune.set_defaults(func=cmd_tune)

    p_bench = sub.add_parser("bench", help="benchmark a single configuration")
    add_common(p_bench)
    p_bench.add_argument("--variant", choices=["portable", "arm"], default="arm")
    p_bench.add_argument("--quant", default="Q4_0")
    p_bench.add_argument("--threads", type=int, default=0)
    p_bench.add_argument("--flash-attn", action="store_true")
    p_bench.add_argument("--base-gguf", default="")
    p_bench.add_argument("--name", default="")
    p_bench.add_argument("--workload", default="")
    p_bench.add_argument("--reps", type=int, default=3)
    p_bench.set_defaults(func=cmd_bench)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
