"""Turn a TuneReport into artifacts: JSON, markdown and (optionally) charts.

The markdown is what a human reads; the JSON and lockfile are what other tools
(or a deploy step) consume. Charts are a nice to have and only render if
matplotlib is installed, so the core tool keeps zero hard third party deps.
"""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

from .search import TuneReport, pareto_front
from .space import BenchResult, Workload


def _fmt(x: float, unit: str = "") -> str:
    return f"{x:,.1f}{unit}"


def _table(rows: list[list[str]], header: list[str]) -> str:
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("| " + " | ".join("---" for _ in header) + " |")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def build_summary(report: TuneReport) -> dict:
    front = pareto_front(report.trials)
    return {
        "generated": datetime.now(timezone.utc).isoformat(),
        "model": {
            "name": report.model.name,
            "repo": report.model.repo,
            "params": report.best.model_params,
        },
        "objective": report.objective,
        "workload": {
            "n_prompt": report.workload.n_prompt,
            "n_gen": report.workload.n_gen,
            "reps": report.workload.reps,
        },
        "host": {
            "arch": report.cpu.arch,
            "cores": report.cpu.cores,
            "model": report.cpu.model,
            "features": sorted(report.cpu.features),
            "backend": report.best.backend,
            "llama_commit": report.best.build_commit,
        },
        "baseline": _result_dict(report.baseline, report.workload),
        "best": _result_dict(report.best, report.workload),
        "headline": {
            "decode_speedup_x": round(report.speedup_vs_baseline(), 2),
            "size_reduction_pct": round(100 * report.size_reduction(), 1),
            "arm_build_speedup_x": round(report.build_speedup(), 2),
        },
        "pareto_front": [_result_dict(t, report.workload) for t in front],
        "trials": [_result_dict(t, report.workload) for t in report.trials],
    }


def _result_dict(r: BenchResult, workload: Workload) -> dict:
    return {
        "config": r.config.to_dict(),
        "pp_tps": round(r.pp_tps, 3),
        "tg_tps": round(r.tg_tps, 3),
        "workload_tps": round(r.effective_tps(workload), 3),
        "size_mb": round(r.model_size_mb, 2),
        "ok": r.ok,
        "error": r.error,
    }


def write_json(report: TuneReport, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "results.json"
    path.write_text(json.dumps(build_summary(report), indent=2) + "\n", encoding="utf-8")
    return path


def write_lockfile(report: TuneReport, out_dir: Path) -> Path:
    """A small, deploy-ready description of the winning configuration."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = report.best.config
    lock = {
        "model": report.model.name,
        "build": cfg.build,
        "quant": cfg.quant,
        "threads": cfg.threads,
        "flash_attn": cfg.flash_attn,
        "cache_type_k": cfg.cache_type_k,
        "cache_type_v": cfg.cache_type_v,
        "n_batch": cfg.n_batch,
        "llama_run_command": _suggested_command(report),
    }
    path = out_dir / "armtune.lock.json"
    path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return path


def _suggested_command(report: TuneReport) -> str:
    cfg = report.best.config
    parts = [
        "llama-cli",
        f"-m {report.model.name}-{cfg.quant}.gguf",
        f"-t {cfg.threads}",
        f"-ctk {cfg.cache_type_k}",
        f"-ctv {cfg.cache_type_v}",
        f"-b {cfg.n_batch}",
    ]
    if cfg.flash_attn:
        parts.append("-fa on")
    return " ".join(parts)


def write_markdown(report: TuneReport, out_dir: Path, charts: list[str] | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    b, best = report.baseline, report.best
    front = pareto_front(report.trials)

    lines: list[str] = []
    lines.append(f"# armtune report: {report.model.name}")
    lines.append("")
    lines.append(
        f"Tuned for **{report.objective}** on **{report.cpu.model}** "
        f"({report.cpu.arch}, {report.cpu.cores} cores)."
    )
    lines.append("")
    lines.append(f"Arm features in use: `{report.cpu.feature_summary}`  ")
    lines.append(f"llama.cpp build: `{best.build_commit or 'unknown'}`  ")
    lines.append(f"Workload: `{report.workload.label()}`, {report.workload.reps} reps each")
    lines.append("")

    lines.append("## Headline")
    lines.append("")
    lines.append(
        f"- Decode speed went from **{_fmt(b.tg_tps)} tok/s** to "
        f"**{_fmt(best.tg_tps)} tok/s**, a **{report.speedup_vs_baseline():.2f}x** speedup."
    )
    lines.append(
        f"- Model shrank from **{_fmt(b.model_size_mb, ' MB')}** to "
        f"**{_fmt(best.model_size_mb, ' MB')}**, a **{100 * report.size_reduction():.0f}%** reduction."
    )
    if report.build_speedup() > 0:
        lines.append(
            f"- The Arm-optimized build alone (same quant) is "
            f"**{report.build_speedup():.2f}x** faster than a plain portable build."
        )
    lines.append("")

    lines.append("## Before and after")
    lines.append("")
    lines.append(_table(
        [
            [
                "baseline",
                b.config.describe(),
                _fmt(b.pp_tps),
                _fmt(b.tg_tps),
                _fmt(b.effective_tps(report.workload)),
                _fmt(b.model_size_mb),
            ],
            [
                "tuned",
                best.config.describe(),
                _fmt(best.pp_tps),
                _fmt(best.tg_tps),
                _fmt(best.effective_tps(report.workload)),
                _fmt(best.model_size_mb),
            ],
        ],
        ["", "config", "prefill tok/s", "decode tok/s", "workload tok/s", "size MB"],
    ))
    lines.append("")

    if report.build_pair:
        lines.append("## Arm build vs portable build (same quant)")
        lines.append("")
        rows = []
        for name in ("portable", "arm"):
            r = report.build_pair.get(name)
            if r:
                rows.append([name, _fmt(r.pp_tps), _fmt(r.tg_tps)])
        lines.append(_table(rows, ["build", "prefill tok/s", "decode tok/s"]))
        lines.append("")

    lines.append("## Pareto front (size vs decode speed)")
    lines.append("")
    lines.append("These configs are not beaten on both size and speed at once, so they are the ones worth shipping depending on your memory budget.")
    lines.append("")
    lines.append(_table(
        [[t.config.describe(), _fmt(t.model_size_mb), _fmt(t.tg_tps)] for t in front],
        ["config", "size MB", "decode tok/s"],
    ))
    lines.append("")

    if charts:
        lines.append("## Charts")
        lines.append("")
        for chart in charts:
            lines.append(f"![chart]({chart})")
            lines.append("")

    lines.append("## All trials")
    lines.append("")
    ok_trials = [t for t in report.trials if t.ok]
    ok_trials.sort(
        key=lambda t: t.score(report.objective, report.workload),
        reverse=True,
    )
    lines.append(_table(
        [
            [
                t.config.describe(),
                _fmt(t.pp_tps),
                _fmt(t.tg_tps),
                _fmt(t.effective_tps(report.workload)),
                _fmt(t.model_size_mb),
            ]
            for t in ok_trials
        ],
        ["config", "prefill tok/s", "decode tok/s", "workload tok/s", "size MB"],
    ))
    lines.append("")
    lines.append("---")
    lines.append(f"_Generated by armtune on {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} "
                 f"using Python {platform.python_version()}._")
    lines.append("")

    path = out_dir / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_charts(report: TuneReport, out_dir: Path) -> list[str]:
    """Render charts if matplotlib is available; return relative filenames."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    made: list[str] = []
    ok = [t for t in report.trials if t.ok]

    # Decode speed per config.
    if ok:
        ok_sorted = sorted(ok, key=lambda t: t.tg_tps)
        labels = [t.config.describe() for t in ok_sorted]
        values = [t.tg_tps for t in ok_sorted]
        fig, ax = plt.subplots(figsize=(9, max(3, 0.4 * len(labels))))
        ax.barh(labels, values, color="#1f9e89")
        ax.set_xlabel("decode tok/s")
        ax.set_title(f"{report.model.name}: decode speed by config")
        fig.tight_layout()
        fig.savefig(out_dir / "decode_speed.png", dpi=120)
        plt.close(fig)
        made.append("decode_speed.png")

    # Size vs speed with the Pareto front highlighted.
    front = set(id(t) for t in pareto_front(report.trials))
    if ok:
        fig, ax = plt.subplots(figsize=(7, 5))
        for t in ok:
            on_front = id(t) in front
            ax.scatter(
                t.model_size_mb,
                t.tg_tps,
                color="#de4968" if on_front else "#8c8c8c",
                s=70 if on_front else 40,
                edgecolor="black" if on_front else "none",
                zorder=3 if on_front else 2,
            )
        ax.set_xlabel("model size (MB)")
        ax.set_ylabel("decode tok/s")
        ax.set_title(f"{report.model.name}: size vs speed (Pareto in red)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "size_vs_speed.png", dpi=120)
        plt.close(fig)
        made.append("size_vs_speed.png")

    return made
