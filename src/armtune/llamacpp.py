"""Fetch, build and drive llama.cpp.

armtune does not vendor llama.cpp. It checks out a pinned revision into a cache
directory and builds two flavours of it: a deliberately plain "portable" build
and an "arm" build that turns on the Arm architecture extensions and KleidiAI.
Comparing those two is the core of the Arm story.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from .system import CpuInfo

# Pinned so results are reproducible. Override with ARMTUNE_LLAMA_REF if you
# want to track a newer build.
LLAMA_REPO = os.environ.get("ARMTUNE_LLAMA_REPO", "https://github.com/ggml-org/llama.cpp.git")
LLAMA_REF = os.environ.get("ARMTUNE_LLAMA_REF", "b9860")


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    printable = " ".join(str(c) for c in cmd)
    print(f"  $ {printable}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def _arch_flags(variant: str, cpu: CpuInfo) -> list[str]:
    """cmake flags that make the two build variants meaningfully different.

    On Arm the portable build is pinned to baseline armv8-a with KleidiAI off,
    which is the slow path. The arm build lets cmake use -mcpu=native and turns
    KleidiAI on. On x86 there is nothing Arm to toggle, so both variants build
    the same and we only use them to validate the pipeline end to end.
    """
    if not cpu.is_arm:
        return ["-DGGML_NATIVE=ON", "-DGGML_CPU_KLEIDIAI=OFF"]

    if variant == "portable":
        return [
            "-DGGML_NATIVE=OFF",
            "-DGGML_CPU_ARM_ARCH=armv8-a",
            "-DGGML_CPU_KLEIDIAI=OFF",
        ]
    return [
        "-DGGML_NATIVE=ON",
        "-DGGML_CPU_KLEIDIAI=ON",
    ]


class LlamaCpp:
    def __init__(self, workdir: Path, cpu: CpuInfo):
        self.workdir = workdir
        self.cpu = cpu
        self.src = workdir / "llama.cpp"
        self.build_root = workdir / "builds"

    def ensure_source(self) -> None:
        if (self.src / "CMakeLists.txt").exists():
            return
        self.workdir.mkdir(parents=True, exist_ok=True)
        print(f"Fetching llama.cpp {LLAMA_REF}", flush=True)
        # Shallow fetch of the exact ref keeps the download small.
        self.src.mkdir(parents=True, exist_ok=True)
        _run(["git", "init", "-q"], cwd=self.src)
        _run(["git", "remote", "add", "origin", LLAMA_REPO], cwd=self.src)
        try:
            _run(["git", "fetch", "-q", "--depth", "1", "origin", LLAMA_REF], cwd=self.src)
        except subprocess.CalledProcessError:
            # Some refs (branch names) need a normal fetch.
            _run(["git", "fetch", "-q", "--depth", "1", "origin"], cwd=self.src)
        _run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=self.src)

    def build_dir(self, variant: str) -> Path:
        return self.build_root / variant

    def bench_bin(self, variant: str) -> Path:
        return self.build_dir(variant) / "bin" / "llama-bench"

    def quantize_bin(self, variant: str) -> Path:
        return self.build_dir(variant) / "bin" / "llama-quantize"

    def build(self, variant: str, jobs: int | None = None) -> Path:
        if variant not in ("portable", "arm"):
            raise ValueError(f"unknown build variant: {variant}")
        bench = self.bench_bin(variant)
        if bench.exists():
            print(f"Build '{variant}' already present, skipping", flush=True)
            return self.build_dir(variant)

        self.ensure_source()
        build_dir = self.build_dir(variant)
        build_dir.mkdir(parents=True, exist_ok=True)

        configure = [
            "cmake",
            "-S", str(self.src),
            "-B", str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DLLAMA_CURL=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_SERVER=OFF",
        ]
        configure += _arch_flags(variant, self.cpu)

        print(f"Configuring '{variant}' build", flush=True)
        _run(configure)

        jobs = jobs or (os.cpu_count() or 2)
        print(f"Compiling '{variant}' build with {jobs} jobs", flush=True)
        _run([
            "cmake", "--build", str(build_dir),
            "--target", "llama-bench", "llama-quantize",
            "-j", str(jobs),
        ])

        if not bench.exists():
            raise RuntimeError(f"build finished but {bench} is missing")
        return build_dir

    def quantize(self, variant: str, src_gguf: Path, quant: str, out_gguf: Path) -> Path:
        """Produce a quantized GGUF from a higher precision source model."""
        if out_gguf.exists():
            return out_gguf
        if quant == "F16":
            # Nothing to do, the source is already what we want.
            shutil.copy2(src_gguf, out_gguf)
            return out_gguf
        quant_bin = self.quantize_bin(variant)
        if not quant_bin.exists():
            self.build(variant)
        out_gguf.parent.mkdir(parents=True, exist_ok=True)
        _run([str(quant_bin), str(src_gguf), str(out_gguf), quant])
        return out_gguf


def check_toolchain() -> list[str]:
    """Return a list of missing build tools so the CLI can complain early."""
    missing = []
    for tool in ("git", "cmake"):
        if shutil.which(tool) is None:
            missing.append(tool)
    if shutil.which("cc") is None and shutil.which("gcc") is None and shutil.which("clang") is None:
        missing.append("a C/C++ compiler")
    return missing


if __name__ == "__main__":
    # Small manual smoke test: python -m armtune.llamacpp <variant>
    from .system import detect_cpu

    variant = sys.argv[1] if len(sys.argv) > 1 else "arm"
    lc = LlamaCpp(Path.home() / ".cache" / "armtune", detect_cpu())
    lc.build(variant)
