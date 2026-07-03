"""Model handling: download a base GGUF and hand out quantized variants.

We download the highest precision GGUF once (F16 by default) and let
llama-quantize derive the smaller variants from it. That keeps the whole thing
self contained: no dependency on someone else having published the exact quant
mix we want to compare.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .llamacpp import LlamaCpp

HF_BASE = "https://huggingface.co"


@dataclass
class ModelSpec:
    """Where the base model comes from and how to name its variants."""

    name: str
    repo: str
    base_file: str

    def base_url(self) -> str:
        return f"{HF_BASE}/{self.repo}/resolve/main/{self.base_file}"


# A small instruct model with a published F16 GGUF. Small on purpose so a full
# tuning sweep finishes in a few minutes on a CI runner.
DEFAULT_MODEL = ModelSpec(
    name="qwen2.5-0.5b-instruct",
    repo="Qwen/Qwen2.5-0.5B-Instruct-GGUF",
    base_file="qwen2.5-0.5b-instruct-fp16.gguf",
)


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "armtune"})
    token = os.environ.get("HF_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length", "0"))
        read = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            read += len(chunk)
            if total:
                pct = 100 * read / total
                print(f"\r  {read >> 20} / {total >> 20} MiB ({pct:4.1f}%)", end="", flush=True)
    print("", flush=True)
    tmp.rename(dest)


class ModelStore:
    def __init__(self, root: Path, llama: LlamaCpp):
        self.root = root
        self.llama = llama
        self.root.mkdir(parents=True, exist_ok=True)

    def base_gguf(self, spec: ModelSpec) -> Path:
        dest = self.root / spec.name / spec.base_file
        if not dest.exists():
            _download(spec.base_url(), dest)
        return dest

    def variant_gguf(self, spec: ModelSpec, quant: str, build_variant: str = "arm") -> Path:
        out = self.root / spec.name / f"{spec.name}-{quant}.gguf"
        if out.exists():
            return out
        base = self.base_gguf(spec)
        print(f"Quantizing {spec.name} to {quant}", flush=True)
        return self.llama.quantize(build_variant, base, quant, out)
