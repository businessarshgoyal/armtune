# armtune

Auto-tune local LLM inference for Arm64 and prove the speedup.

`armtune` takes a small language model, builds llama.cpp two different ways,
sweeps the settings that actually move the needle on Arm CPUs, and hands you the
fastest configuration it can find together with a report that shows the before
and after. It is built for the Arm Create: AI Optimization Challenge (Cloud AI
track), and every number in this repo comes from a real Arm64 machine.

The twist: you do not need Arm hardware to trust the results. The benchmark runs
on GitHub's free Arm64 runners, so anyone can open the Actions tab, press run,
and get the same numbers on the same silicon.

## Results on Arm64

These numbers come from a full tune of Qwen2.5 0.5B Instruct on a GitHub hosted
`ubuntu-24.04-arm` runner (4 vCPU, a Neoverse V2 class core with `dotprod`,
`i8mm`, `bf16` and `sve2`). The run that produced them is
[here](https://github.com/businessarshgoyal/armtune/actions/runs/28642535552),
and the full artifacts are in [`results/`](results/report.md).

| | config | decode tok/s | size MB |
| --- | --- | --- | --- |
| baseline | portable build, F16 | 23.1 | 1,202 |
| tuned | arm build, Q4_0, flash attention on | 116.2 | 403 |

- Decode speed went up **5.03x**, from 23.1 to 116.2 tokens per second.
- The model got **66%** smaller, from 1,202 MB to 403 MB.
- Holding the quantization fixed, just switching from the portable build to the
  Arm build (dotprod, i8mm, KleidiAI) was worth **2.18x** on decode and close to
  6x on prefill, which is the part most people leave on the table.

## Why this exists

Running an LLM on an Arm server (Graviton, Ampere, and friends) can be several
times faster than the config most people end up with, and the win is basically
free. The catch is that the fast path is spread across a dozen knobs:

- the build has to enable the Arm dot-product and 8-bit matmul extensions and
  the KleidiAI micro-kernels, otherwise the quantized matmul kernels fall back
  to plain NEON,
- the weights should be quantized to a type those kernels like (`Q4_0` gets
  repacked at load time into an i8mm-friendly layout),
- the thread count, flash attention flag and KV cache precision all interact
  with the core count and memory bandwidth of the specific machine.

Nobody wants to benchmark that grid by hand. `armtune` does it for you and,
just as importantly, writes down the evidence.

## What you get

Running a tune produces three artifacts in `results/`:

- `report.md` a human readable before/after with a Pareto front and every trial,
- `results.json` the same data in machine readable form for dashboards or CI,
- `armtune.lock.json` a small, deploy ready description of the winning config
  plus the exact command to serve it.

If `matplotlib` is installed you also get two PNG charts.

## Quickstart

You need Python 3.10+, `git`, `cmake` and a C/C++ compiler. `armtune` fetches
and builds a pinned llama.cpp on its own.

```bash
git clone https://github.com/businessarshgoyal/armtune.git
cd armtune
pip install -e ".[charts]"

# What am I running on, and can I build?
armtune info

# Tune the default 0.5B model for chat latency and write results/
armtune tune --objective latency
```

Point it at any GGUF model that has a high precision base file on Hugging Face:

```bash
armtune tune --base-gguf Qwen/Qwen2.5-1.5B-Instruct-GGUF:qwen2.5-1.5b-instruct-fp16.gguf \
             --name qwen2.5-1.5b --objective throughput
```

Other useful flags: `--quick` (smaller search for a fast smoke run),
`--workload 512,128` (prompt and generation token counts), `--reps 5`,
`--no-charts`.

## Reproduce the Arm64 numbers in CI

The `benchmark-arm64` workflow runs the whole tune on an `ubuntu-24.04-arm`
runner. To reproduce:

1. Fork this repo (Arm64 runners are free for public repositories).
2. Open the Actions tab, pick "benchmark-arm64" and press "Run workflow".
3. When it finishes, the report shows up in the run summary and the full
   `results/` directory is attached as an artifact.

The committed results under `results/` were produced by exactly that workflow.

## How the search works

A full grid over build, quantization, thread count, flash attention, KV cache
type and batch size is hundreds of benchmarks. Most of those knobs are close to
independent, so `armtune` walks them one stage at a time (coordinate descent):

1. build variant, at a fixed quant, so the Arm build win is measured on its own,
2. quantization, on the winning build,
3. thread count,
4. flash attention,
5. KV cache precision.

Each stage keeps the best value found and moves on. That reaches a very good
config in well under twenty benchmarks instead of hundreds. Along the way every
trial is recorded, so the report can also show the Pareto front of size against
speed for people who care more about memory than raw tokens per second.

The objective decides what "best" means:

- `latency` maximizes decode speed, which is what a chat user feels,
- `throughput` maximizes end-to-end tokens per second for the selected workload,
  accounting for the time spent in both prefill and decode,
- `balanced` sits in between.

## Project layout

```
src/armtune/
  system.py     detect the host CPU and its Arm features
  llamacpp.py   fetch and build the portable and arm llama.cpp variants
  models.py     download a base GGUF and derive quantized variants
  bench.py      run llama-bench and parse its JSON
  space.py      the knobs, a run config and a benchmark result
  search.py     the staged auto-tuner and the Pareto front
  report.py     markdown, JSON, lockfile and charts
  cli.py        the command line interface
tests/          unit tests that run without compiling anything
.github/workflows/
  ci.yml            lint and unit tests on x86 and Arm64
  benchmark-arm64   the real Arm64 tuning run
```

## Notes and limits

- `armtune` runs on x86 too, so you can validate the pipeline anywhere, but the
  build variants only differ in a meaningful way on Arm. Treat x86 numbers as a
  smoke test, not a result.
- The default model is deliberately small so a full sweep finishes quickly. The
  approach scales to larger models, it just takes longer.
- Quality metrics such as perplexity are out of scope here on purpose. The tool
  optimizes speed and size, which are the knobs with clean, repeatable numbers.

## License

Apache 2.0. See [LICENSE](LICENSE).
