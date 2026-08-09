# Investigation: batch-1 decode does not scale to the M3 Ultra (2026-08)

## The problem

Generating text (batch-1 decode) with LiteRT-LM — the engine behind Chrome's Built-In
AI — gets **no faster on a bigger Apple GPU**. Same binary, same model, same command:

| Qwen3-4B | M1 Max (400 GB/s, 32 cores) | M3 Ultra (819 GB/s, 80 cores) | ratio |
|---|---:|---:|---:|
| Prefill | 604 tok/s | 1,845 tok/s | **3.05×** — scales |
| Decode | 52.4 tok/s | 48.7 tok/s | **0.93×** — the big machine loses |

Meanwhile llama.cpp on the *same machines, same model, same quantization* decodes at
64.05 → 149.25 tok/s (**2.33×**) — so the hardware is innocent and the ceiling is real.

**Verdict:** the defect lives in **ML Drift core** (the closed-source GPU engine beneath
LiteRT): ~1,094 op-granular kernels per token encoded into *serial* Metal compute
encoders — an implicit whole-GPU barrier after every kernel — whose drain cost grows with
GPU size. The host stack (LiteRT-LM, LiteRT, Dawn) is exonerated by measurement.

## The finding in five bullets

1. Per token, ML Drift executes ~1,094 op-granular kernels; serial encoders put an
   implicit full-GPU barrier after every one *(measured: dispatch counts + encoder types)*.
2. The same 256-kernel chunks take 2,745 µs on an M1 Max and 4,612 µs on an M3 Ultra —
   the bigger GPU is 1.68× slower on identical work *(measured)*.
3. llama.cpp launches a similar number of kernels (~725/token) but uses
   `MTLDispatchTypeConcurrent` encoders — few serialization points — and scales 2.33×
   *(measured)*.
4. The host stack contributes ≈ 0.00 ms/token on the M3 Ultra; Dawn is exonerated
   *(measured)*.
5. Fix (both in ML Drift core): **kernel fusion**, which benefits both backends and is
   the item that moves Chrome — Chrome runs the WebGPU path, and WebGPU gives the
   application no dispatch-concurrency control — plus concurrent encoding on the
   direct-Metal path, a win for Metal embedders and the cheapest way to validate the
   mechanism at production scale *(source + measured)*.

## Findings at a glance (all measured)

| Qwen3-4B Q4, decode | M1 Max | M3 Ultra |
|---|---:|---:|
| llama.cpp (ceiling) | 64.05 tok/s · 46% of bus | 149.25 tok/s · 50% of bus |
| LiteRT-LM | 57–63 tok/s · 44% of bus | 47.8 tok/s · **16%** of bus |
| ceiling ratio | 0.88–0.98 | **0.32** |
| GPU busy during decode | 85–98% | ~100% |
| host-serial cost /token | ~2.0–2.6 ms | **≈ 0.00 ms** |
| same 256-kernel chunk, GPU time | 2,745 µs | **4,612 µs (1.68× slower)** |
| kernel launches /token | 1,094 (ML Drift) vs ~725 (llama.cpp) | same graphs |
| encoder type | ML Drift: **serial** (both backends) · llama.cpp: **concurrent** (70/70) | |

The fix and its acceptance test (`ceiling ratio ≥ 0.85 on an Ultra-class Mac`, checked by
`./check.sh` in this folder) are in `IMPROVEMENT_PLAN.md`. Note the deployment fact that
frames it: Chrome runs the **WebGPU/Dawn** backend, where the application controls no
dispatch concurrency — so kernel **fusion is the item that moves Chrome**, while the
concurrent-encoder change applies to the direct-Metal path (a Metal-embedder win and the
cheapest mechanism validation).

## Files

| File | What it is |
|---|---|
| `check.sh` | **The fix-check.** Measures this machine's ceiling ratio and prints PASS/PARTIAL/FAIL. Run it with no arguments — it asks about run mode and diagnosis (flags exist for CI). Requires the shared root setup (`../../setup.sh` first). |
| `INVESTIGATION.md` | **The complete report.** Background for a cold reader, the eight steps as they happened, the mechanism, the layer-by-layer verdict, sixteen falsified hypotheses, next steps. Start here. |
| `IMPROVEMENT_PLAN.md` | The fix plan: workstreams W1–W8 with owners, measured targets, and the W0 (M3 Ultra verification) result. |
| `REPRODUCE.md` | Copy-pasteable commands to reproduce every key figure using the tools in `../../tools/`. |
| `RUNBOOK_M3U.md` | The second-machine measurement protocol exactly as it was executed on 2026-08-08. |
| `data/m1-max/` | Raw interposer traces, M1 Max: Metal path, Dawn path, pip CLI, and gemma4-2b (gzipped JSONL — one event per Metal command buffer with GPU timestamps, kernel names, and commit backtraces). |
| `data/m3-ultra/` | Raw interposer trace + llama-bench output from the M3 Ultra run that decided the investigation. |

To re-analyze any trace without re-running anything:

```bash
gunzip -k data/m3-ultra/qwen_pip.jsonl.gz
python3 ../../tools/analyze_spy.py  data/m3-ultra/qwen_pip.jsonl   # census, GPU busy
python3 ../../tools/analyze_token.py data/m3-ultra/qwen_pip.jsonl  # per-token timeline
```

## Provenance

All numbers were measured 2026-08-07/08 on an Apple M1 Max (MacBookPro18,2, 64 GB,
macOS 26.6) and an Apple M3 Ultra (Mac Studio, 96 GB), with browsers closed and the
loaded GPU backend verified per run. The investigation documents sixteen falsified
hypotheses along the way — read `INVESTIGATION.md` §15 before proposing an alternative
theory; it is probably in there.
