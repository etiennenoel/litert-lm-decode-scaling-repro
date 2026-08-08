# Investigation: batch-1 decode does not scale to the M3 Ultra (2026-08)

**Verdict:** the defect lives in **ML Drift core** (the closed-source GPU engine beneath
LiteRT): ~1,094 op-granular kernels per token encoded into *serial* Metal compute
encoders — an implicit whole-GPU barrier after every kernel — whose drain cost grows with
GPU size. The host stack (LiteRT-LM, LiteRT, Dawn) is exonerated by measurement.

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
`./check.sh` in this folder) are in `IMPROVEMENT_PLAN.md`. On Chrome's WebGPU path,
kernel **fusion is the only structural fix** — WebGPU semantics forbid concurrent
dispatch.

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
