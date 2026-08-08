# LiteRT-LM decode does not scale with the GPU on Apple silicon — reproduction & fix-check

This repository lets anyone **reproduce**, **understand**, and **verify the fix for** a
performance defect in the LiteRT-LM / ML Drift GPU stack (the engine behind Chrome's
Built-In AI on macOS):

> **Generating text (batch-1 decode) gets no faster on a bigger Apple GPU.** An
> M3 Ultra (819 GB/s, 80 GPU cores) decodes a 4B model *slower* than a 2021 M1 Max
> (400 GB/s, 32 cores), while llama.cpp on the *same machines, same model, same
> quantization* scales 2.33× between them.

Measured 2026-08-08, Qwen3-4B Q4, decode tokens/second:

| Engine | Apple M1 Max | Apple M3 Ultra | scaling |
|---|---:|---:|---:|
| llama.cpp (the ceiling) | 64.05 | 149.25 | **2.33×** |
| LiteRT-LM (Chrome's engine) | 57–63 | **48** | **0.86×** |
| LiteRT-LM ÷ ceiling | 0.88–0.98 | **0.32** | |

**Root cause** (full evidence chain in
[`investigations/2026-08-m3-ultra-decode-scaling/INVESTIGATION.md`](investigations/2026-08-m3-ultra-decode-scaling/INVESTIGATION.md)):
ML Drift lowers one decode step into **~1,100 tiny GPU kernels inside *serial* Metal
compute encoders** — an implicit whole-GPU barrier after every kernel. The cost of each
drain-and-refill grows with GPU size, so the identical kernel chain runs **1.68× slower
on the 80-core M3 Ultra than on the 32-core M1 Max**, drawing 16% of the machine's memory
bandwidth where llama.cpp draws 50% (llama.cpp uses a *similar* number of kernels, but
concurrent encoders with explicit barriers). The host stack — LiteRT-LM, LiteRT, Dawn —
is exonerated by measurement: on the M3 Ultra the GPU is ~100% occupied and host cost is
≈ 0.00 ms/token.

## Quick start

Requirements: an Apple-silicon Mac, [Homebrew](https://brew.sh), Python ≥ 3.10, ~6 GB of
disk for models. Quit browsers and other GPU apps before benchmarking.

```bash
./setup.sh                                                # shared setup: llama.cpp, venv with litert-lm,
                                                          # models, probe                (~10 min first time)
./investigations/2026-08-m3-ultra-decode-scaling/check.sh # is THIS defect fixed here?  (~10 min)
```

Each investigation ships its own `check.sh` (the root only carries shared
infrastructure). This one runs LiteRT-LM and llama.cpp on the identical model and prints
the **ceiling ratio** (LiteRT-LM decode ÷ llama.cpp decode) with a verdict:

- **PASS** — ratio ≥ 0.85: the engine is at practical parity on this machine.
- **PARTIAL** — 0.50–0.85: improved, not at parity.
- **FAIL** — < 0.50: the defect is alive (today's M3 Ultra state: 0.32).

The defect only *shows* on large GPUs (M1-class machines already pass at 0.88–0.98), so
**the meaningful place to run `check.sh` is an Ultra-class Mac.** Run it with no
arguments and it asks two questions: full (~10 min) or quick (~3 min) mode, and whether
to also capture a Metal-level trace of the decode — the trace prints the engine's
structure (kernels per token, GPU occupancy, chunk timings), which shows whether a
candidate fix actually changed the encoding rather than just the score. For automation,
the same choices exist as flags (`--full/--quick`, `--diagnose/--no-diagnose`); with no
TTY and no flags it defaults to a full run without diagnosis.

## What's in this repository

```
README.md                  ← you are here
setup.sh                   ← one-time shared setup (deps, models, probe build)
tools/
  mtl_spy.mm               ← Metal interposer: per-command-buffer GPU timestamps, kernel
                             names, dispatch types, backtraces (~1% overhead)
  analyze_spy.py           ← trace census: buffers/token, GPU occupancy, serialization
  analyze_token.py         ← per-token microsecond timelines & wait attribution
investigations/
  2026-08-m3-ultra-decode-scaling/
    README.md              ← findings summary + file map
    check.sh               ← the "is THIS defect fixed?" script (PASS/PARTIAL/FAIL)
    INVESTIGATION.md       ← the complete report (background → steps → mechanism → verdict)
    IMPROVEMENT_PLAN.md    ← the fix plan: workstreams, owners, acceptance test
    REPRODUCE.md           ← step-by-step commands to reproduce every key figure
    RUNBOOK_M3U.md         ← the second-machine protocol as executed
    data/                  ← the raw measurement traces (M1 Max + M3 Ultra)
models/                    ← downloaded by setup.sh (git-ignored)
results/                   ← your check.sh reports land here (git-ignored)
```

## The finding in five bullets

1. Per token, ML Drift executes ~1,094 op-granular kernels; serial encoders put an
   implicit full-GPU barrier after every one *(measured: dispatch counts + encoder types)*.
2. The same 256-kernel chunks take 2.75 ms on an M1 Max and 4.61 ms on an M3 Ultra —
   the bigger GPU is 1.68× slower on identical work *(measured)*.
3. llama.cpp launches a similar number of kernels (~725/token) but uses
   `MTLDispatchTypeConcurrent` encoders — few serialization points — and scales 2.33×
   *(measured)*.
4. The host stack contributes ≈ 0.00 ms/token on the M3 Ultra; Dawn is exonerated
   *(measured)*.
5. Fix: concurrent encoding + kernel fusion in ML Drift core. On the WebGPU path — which
   is Chrome's path — WebGPU semantics forbid concurrent dispatch, so **fusion is the
   only fix for Chrome** *(source + measured; see IMPROVEMENT_PLAN.md)*.

## Provenance

All numbers were measured on an Apple M1 Max (MacBookPro18,2, 64 GB, macOS 26.6) and an
Apple M3 Ultra (Mac Studio, 96 GB) with browsers closed and the loaded GPU backend
verified per run. Raw traces are in `investigations/*/data/`. The investigation also
documents its own sixteen falsified hypotheses — read `INVESTIGATION.md` §15 before
proposing an alternative theory; it is probably in there.
