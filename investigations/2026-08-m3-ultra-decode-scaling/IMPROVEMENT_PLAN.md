# Closing the decode gap: a plan to bring LiteRT-LM to the hardware ceiling

> Companion to `INVESTIGATION.md`, which holds the complete evidence chain and the
> stack-level attribution this plan acts on.

**Date:** 2026-08-08
**Basis:** every number here traces to `COMMAND_BUFFER_ATTRIBUTION.md` (measured on M1 Max,
2026-08-07) or to the consumer-hardware source table (llama.cpp-class native engines).
Claims are tagged **[measured]** / **[inferred]**.

## 1. The target, stated as a number

> **Revised 2026-08-08 after measuring the ceiling directly.** An earlier revision quoted
> ceiling figures (96 / 197 tok/s) from the consumer-hardware CSV; those were not
> measurements — the M3 Ultra cell is exactly the M1 Max cell × the bandwidth ratio
> (96 × 819/400 = 196.6), i.e. an extrapolation. The figures below are measured.

The ceiling is not theoretical peak bandwidth — it is what a well-tuned engine delivers
on the same silicon, same model, same quantization. Both rows are now **measured**:

| Machine | llama.cpp ceiling (Qwen3-4B Q4_K_M) | LiteRT-LM today | Ceiling ratio |
|---|---:|---:|---:|
| Apple M1 Max (400 GB/s) | **64.05 ± 0.37** [measured] | 56.5 (Metal) / 62.7 (Dawn) | **0.88–0.98** |
| Apple M3 Ultra (819 GB/s) | **149.25 ± 0.90** [measured 2026-08-08] | 47.8–48.7 | **0.32** |

Sources: `llama-bench` build `cb26014d9`, Metal, `-p 256 -n 256 -r 3`, browsers closed —
M1 Max tg256 = 64.05 ± 0.37 (pp256 882); M3 Ultra tg256 = 149.25 ± 0.90 (pp256 2535),
raw output in `results/m3u-2026-08-08/llama_bench.txt`. An interim revision projected the
M3U ceiling at ~96 from ggml-org/llama.cpp discussion #4167's 7B Ultra scaling (1.51×);
the direct measurement shows the current build scales this model **2.33×** M1 Max →
M3 Ultra — bandwidth-proportional (effective bandwidth fraction ~45% on both machines).
The old #4167 table (2023 build) understates modern Ultra scaling; the projection was an
underestimate, and the real gap is wider.

This reframes the problem sharply:

- **On M1-class chips LiteRT-LM is already near the practical ceiling** (Dawn path within
  2% of llama.cpp on the identical model). Parity is not the problem.
- **The defect is scaling.** llama.cpp gains 2.33× going M1 Max → M3 Ultra; LiteRT-LM
  *loses* ~15%. Two thirds of an Ultra-class machine is currently thrown away.
- **llama.cpp holds ~45% of streaming bandwidth on both machines** (64.05 tok/s = 2.49 GB
  at ~160 of 348 GB/s; 149.25 = 2.49 GB at ~372 of 737 GB/s measured streaming).
  LiteRT-LM holds 44% on M1 Max but **14% on M3 Ultra**. The physics ceiling (~105–110 on
  M1 Max, ~205 on M3 Ultra) is headroom beyond llama.cpp that fusion also chases.

**Definition of done:** ceiling ratio ≥ 0.85 against same-machine, same-model llama.cpp
on every supported Mac — which today reduces to: make decode *scale*, so the M3 Ultra
reaches ≥ 100 tok/s near-term and ≈ 130–150 at parity. The M3 Ultra row is the
acceptance test.

## 1.1 W0 result — the M3 Ultra decomposition (2026-08-08) [measured]

The mtl_spy run on the M3 Ultra (pip/Dawn path, 47.80 tok/s, 3,266 command buffers,
`results/m3u-2026-08-08/`) settles the decision rule **conclusively on the
per-kernel-floor branch**:

- **GPU busy ≈ 100% of the decode window; host-side idle ≈ 0.00 ms/token.** Nothing about
  the M3U's deficit is host, submission, or Dawn overhead.
- **The identical 256-kernel graph chunks run 1.68× slower than on the M1 Max**
  (4,612 µs vs 2,745 µs mean GPU time) — the same kernels, on a GPU with 2.5× the cores.
  Per dependent kernel: ~18.8 µs (M3U) vs ~13.9 µs (M1 Max).
- Buffer census identical (12/token, same 1,094-node graph), submissions fully pipelined
  (0% of commits waited on prior completion; scheduling latency 12 µs).
- This also reconciles the old contradictions: Instruments' "6% encoder time" was
  shader-active time inside command buffers that are 100% occupied but stalled between
  dependent launches; the hog kept its bandwidth because decode draws only ~117 GB/s
  (14%) of 819.

**Consequences for the plan:** W2 (kernel fusion / launch-floor) is confirmed as the
whole game for scaling — its M3U estimate hardens from "2–3×" to "the difference between
14% and ~45% bandwidth efficiency, i.e. ~3×". W3 (async overlap) remains worth ~10–15%
on M1-class machines but contributes ~nothing on the M3U, where the host is already
invisible. Submission-count work stays deprioritized everywhere.

## 2. Why we are below the ceiling [measured]

1. The decode graph is **~1,094 serially-dependent kernels** (Qwen3-4B; gemma4-2b: 1,288)
   — ~30 per transformer layer. llama.cpp/MLX run the same math in a small fraction of the
   launches with fatter fused kernels.
2. Per-dependent-kernel turnaround is ~13.9 µs on M1 Max and ~16.5 µs implied on M3 Ultra
   [inferred] — a floor that wider GPUs do not lower, which is the scaling flatness.
3. Batch-1 matvec kernels achieve 44% of streaming bandwidth vs the ceiling engine's ~63%.
4. The async path is dead code: `RunAsync` silently degrades to sync
   (`litert/runtime/compiled_model.cc:2194`), `post_dispatch_event_` can never be set
   (`ml_drift_delegate/delegate/gpu_backend_metal_litert.mm:254-278`), and the Active-mode
   wait **busy-spins a P-core** for ~85% of decode wall time.
5. Assorted per-token waste: a 32-byte parameter upload that commits and blocks (~0.22 ms),
   read-locks that commit+wait an empty command buffer, O(context) mask rewrites, O(n²)
   token-history copies, per-token hash-map rebuilds and buffer allocation.
6. Entry points disagree: the pip CLI engages the GPU TopK sampler (12 CBs/token),
   `litert_lm_main` samples on CPU (8 CBs/token). Neither is chosen on merit per machine.

## 3. Workstreams

### W0 — Verify the M3 Ultra decomposition (1 day; blocks nothing, informs W2/W3 priority)
Run the `mtl_spy` harness (§8 of COMMAND_BUFFER_ATTRIBUTION.md) on the M3 Ultra.
Decision rule: GPU-busy high ⇒ per-kernel floor confirmed ⇒ W2 is the whole game;
GPU-busy low with large host gaps ⇒ raise W3's priority. Owner: us; tooling is ready.

### W1 — Open-source hygiene (LiteRT-LM repo; independent of vendors; ~1–2 weeks)
- Stop routing the 32 B `FillSingleBufferCacheParamTensor` write through a blocking
  spatial-tensor descriptor upload (batch it with other inputs or use a host-visible
  buffer). [0.2–0.3 ms/token, measured]
- `GetCopyOfTokens()` O(n²), `BindTensorsAndRunDecode` map rebuilds + ~70 `Duplicate()`
  calls, fresh `CreateTensorBuffer` per token, `InitializeAttentionMask` whole-buffer
  rewrite → make all O(1)/amortized. [~0.3–0.8 ms/token, inferred from profile]
- Fix `--//runtime/executor:gpu_accelerator` silent no-op build flag, and
  `--speculative-decoding`'s silent no-op + warmup hang (correctness; unblocks W5).

### W2 — Kernel fusion and serialization-point attack (ML Drift, closed source; the big one)
The vendor ask, with evidence attached. A follow-up measurement (2026-08-08) sharpened
the mechanism: llama.cpp uses ~725 launches/token — the *same order* as ML Drift's
1,094 — but encodes **every compute encoder as `MTLDispatchTypeConcurrent`** (70/70 in
the instrumented run) with explicit barriers only where the graph needs them, while
ML Drift (both backends) uses plain serial encoders: an implicit full-GPU barrier after
*every one* of its 1,094 dispatches. The defect is therefore not launch count per se but
**serialization points × per-drain cost, and per-drain cost grows with GPU width**
(measured: identical chunks 1.68× slower on the 80-core M3U than the 32-core M1 Max).
One deployment fact frames every item below: **Chrome and the pip wheel ship the
WebGPU/Dawn backend — the direct-Metal backend is not what Chrome runs.** A Metal-path
change therefore helps Metal-path embedders and validates the mechanism; it does not, by
itself, move Chrome.

In priority order:
- **Fuse kernels** (~30 per layer → ~6–8: QKV+RoPE, attention core, MLP up+act+down,
  residual+norm). Fewer serialization points *and* fatter kernels, and it benefits
  **both** backends — this is the item that moves Chrome. WebGPU exposes no
  dispatch-concurrency control to the application (barriers are implicit and
  hazard-driven), so on that path the serialization can only be attacked at the graph
  level.
- **Direct-Metal path: switch serial → `MTLDispatchTypeConcurrent` encoders with
  explicit barriers** from the dependency info the engine already holds — what llama.cpp
  does. Two distinct values: a real win for direct-Metal embedders, and **the cheapest
  decisive validation experiment** — one encoding change on the production workload; if
  M3 Ultra decode jumps, the fusion investment is de-risked before it is made. Does not
  help Chrome directly. [mechanism measured; magnitude inferred — §12's experiment at
  full scale]
- **Dawn-internal relaxation (bounded, optional):** Dawn could legally realize WebGPU's
  ordering semantics with concurrent encoders + scoped memory barriers derived from its
  existing usage tracking, overlapping only provably-independent dispatches (QKV, MLP
  halves). On a mostly-serial decode chain the upside is capped — consider only after
  fusion. (Dawn is exonerated of *blame*; this would be enlisting it in the fix.)
- **Occupancy-tune for large GPUs** — grids sized for phones cannot fill 80 cores.
- **Demoted:** the shipped-but-unwired `EncodeWithICB` replay path. Indirect command
  buffers replay *encoding*, not execution — and encode cost is already hidden (host
  ≈ 0.00 ms/token on the M3U). It does not address this defect. Likewise the 256-node
  flush split, measured at ~0.15 ms/token.

Expected: M1 Max → 85–95 tok/s; M3 Ultra → ~100–140 [inferred from the measured
14%→45% efficiency gap].

### W3 — Make async real; overlap host and GPU (ml_drift_delegate + litert; ~2–4 weeks)
- Initialize `post_dispatch_event_` so `PostConvert` signals an `MTLSharedEvent` instead of
  always blocking; remove the Active busy-spin in favor of event listeners.
- Let `RunAsync` actually run async end-to-end (fix the downgrade at
  `compiled_model.cc:2194`); double-buffer decode inputs so token N+1's CPU prep
  (~1–1.5 ms) and sampling (~0.9 ms) overlap token N's GPU execution.
Expected: +10–15% on M1 Max [bounded by the measured 2.6 ms host term]; also frees a P-core.

### W4 — One sampling policy (LiteRT-LM; ~1 week)
Unify entry points: today the GPU sampler engages on the pip CLI but not `litert_lm_main`
[measured]. On M1 Max the GPU-sampler path is *slower* (adds ~2–3 ms GPU/token) — so pick
per-configuration on measurement, not accident, and make the choice observable in logs.
The GPU-sampler loop matters most once W2 shrinks the graph term.

### W5 — Speculative decoding (LiteRT-LM + model side; after W1's flag fixes)
The only lever that beats the serial-dependency floor without touching kernels: K draft
tokens verified in one pass divides the per-token floor by ~K and turns matvecs into
matmuls. Currently a silent no-op that hangs on one checkpoint. Expected ×1.5–2.5 on top
of W2 [inferred, standard results].

### W6 — Chrome layer (separate track)
Attribute the measured 26% browser-vs-native overhead (mojo, stream delivery, renderer
scheduling); fix the 0-byte `program_cache.bin` (every session recompiles shaders → TTFT).

### W7 — Regression harness so this never regresses silently (~1 week, then continuous)
Adopt `decode-perf/` as CI: per-commit decode tok/s, command-buffers/token, GPU-busy %,
and **ceiling ratio** (vs same-machine llama.cpp) on an M1-class and an Ultra-class Mac.
The Ultra machine is mandatory — every failure mode found so far is invisible on small GPUs.

### W8 — Dawn: explicitly no action for decode
Direct measurement reversed the earlier attribution: Dawn's WGSL kernels *beat* the native
Metal path by ~9%, with identical buffer structure. Keep Dawn; the §10.2 asks from the old
doc are nice-to-haves only.

## 4. Sequencing and expected cumulative effect (Qwen3-4B Q4; ratios vs same-machine llama.cpp)

| Phase | Work | M1 Max (est.) | M3 Ultra (est.) |
|---|---|---:|---:|
| today | — | 57–63 (0.88–0.98) | 47.8–48.7 (0.32) |
| 1 | W0 ✅ + W1 + W3 | ~66–70 (≈1.0) | ~50–55 (host is already invisible there) |
| 2 | W2 (fusion / launch floor) | ~75–90 (past llama.cpp, toward physics) | ~100–140 (0.7–0.95) [inferred from the measured 14%→45% efficiency gap] |
| 3 | W5 (speculative decoding) | 1.5–2.5× phase 2 | 1.5–2.5× phase 2 |

Phase 2's M1 Max upside exists because *both* engines idle half the bus on deep-narrow
4B graphs — fusion chases the ~105–110 tok/s physics ceiling, not just llama.cpp parity.
The M3 Ultra column is where the plan succeeds or fails, and W0 measured why: the value
is locked behind fusion, not behind anything the host does.

Verification protocol per change: A/B with the harness on both machines, 3 runs, verified
accelerator registration, browsers closed, `gpu_probe --hog` cross-check when GPU-bound
vs host-bound is in question.

## 5. Ownership map

| Layer | Code | Who can change it |
|---|---|---|
| LiteRT-LM executor/engine | this repo (OSS) | us / community — W1, W4, W5, W7 |
| LiteRT runtime | `@litert` external (OSS) | LiteRT team — W3 (RunAsync downgrade) |
| ml_drift_delegate glue | source visible, ships prebuilt | Google internal rebuild — W3 (event path) |
| ML Drift core (kernels, ICB) | closed | ML Drift team — W2 (the decisive one) |
| TopK samplers | prebuilt dylibs | ML Drift/LiteRT — W4 |
| Chrome integration | Chromium | Chrome — W6 |
