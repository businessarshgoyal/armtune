"""Detect the host CPU so the tuner knows which Arm features it can use.

The interesting bits for LLM inference on Arm are the dot-product and 8-bit
matmul extensions (dotprod / i8mm), plus SVE on newer cores. When those are
present we can lean on KleidiAI micro-kernels and repacked Q4_0 weights, which
is where most of the speedup on Graviton and Ampere comes from.
"""

from __future__ import annotations

import os
import platform
import re
from dataclasses import dataclass, field

# Maps the token that shows up in /proc/cpuinfo "Features" to the name we use
# everywhere else. asimddp is how the kernel spells NEON dotprod.
_ARM_FEATURE_ALIASES = {
    "asimd": "neon",
    "asimddp": "dotprod",
    "i8mm": "i8mm",
    "bf16": "bf16",
    "sve": "sve",
    "sve2": "sve2",
    "fphp": "fp16",
    "asimdhp": "fp16",
}


@dataclass
class CpuInfo:
    arch: str
    is_arm: bool
    cores: int
    model: str
    features: set[str] = field(default_factory=set)

    def has(self, feature: str) -> bool:
        return feature in self.features

    @property
    def feature_summary(self) -> str:
        wanted = ["neon", "dotprod", "i8mm", "bf16", "sve", "sve2"]
        present = [f for f in wanted if f in self.features]
        return ", ".join(present) if present else "none detected"


def _read_cpuinfo() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            return handle.read()
    except OSError:
        return ""


def _parse_arm_features(cpuinfo: str) -> set[str]:
    features: set[str] = set()
    for line in cpuinfo.splitlines():
        if line.lower().startswith("features"):
            _, _, rest = line.partition(":")
            for token in rest.split():
                mapped = _ARM_FEATURE_ALIASES.get(token.strip())
                if mapped:
                    features.add(mapped)
            break
    return features


def _parse_model(cpuinfo: str, arch: str) -> str:
    # x86 exposes "model name", Arm usually only gives part numbers, so fall
    # back to something readable instead of a raw hex id.
    match = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.MULTILINE)
    if match:
        return match.group(1).strip()
    match = re.search(r"^CPU part\s*:\s*(.+)$", cpuinfo, re.MULTILINE)
    if match:
        return f"Arm CPU (part {match.group(1).strip()})"
    return platform.processor() or arch


def detect_cpu() -> CpuInfo:
    arch = platform.machine().lower()
    is_arm = arch in ("aarch64", "arm64")
    cpuinfo = _read_cpuinfo()
    cores = os.cpu_count() or 1

    if is_arm:
        features = _parse_arm_features(cpuinfo)
        # NEON is baseline on every armv8 core even when the flag is missing
        # from an emulated /proc/cpuinfo, so assume it.
        features.add("neon")
    else:
        features = set()

    return CpuInfo(
        arch=arch,
        is_arm=is_arm,
        cores=cores,
        model=_parse_model(cpuinfo, arch),
        features=features,
    )
