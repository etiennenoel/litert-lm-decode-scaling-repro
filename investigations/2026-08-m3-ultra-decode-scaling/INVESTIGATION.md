# Why LLM text generation doesn't get faster on bigger Apple GPUs — and where in the stack the bug lives

**A complete investigation report.**
**Status:** root cause found, measured, and located. Fix plan exists (`IMPROVEMENT_PLAN.md`).
**Dates of work:** 2026-08-07 and 2026-08-08.
**Hardware:** Apple M1 Max (2021 MacBook Pro, 64 GB) and Apple M3 Ultra (2025 Mac Studio, 96 GB) — both measured directly.
**Who should read this:** anyone touching LiteRT-LM, ML Drift, or Chrome Built-In AI performance — no prior context assumed. Part I gives the background; Part II tells what was actually done, step by step; Part III explains what it means; Part IV says exactly what to do next.

Every factual claim is tagged **[measured]** (a number this investigation produced, with the raw data archived in this directory), **[source]** (read from source code or from disassembly of the shipped binaries), or **[inferred]** (a conclusion the evidence supports but does not directly prove — there is exactly one load-bearing inference left, and §12 describes the experiment that would close it).

---

# Part I — Background: the system, the workload, and the problem

## 1. The software stack, layer by layer

When Chrome's Built-In AI (or the `litert-lm` command line tool) runs a language model on a Mac's GPU, five layers of software are involved. Understanding which layer does what is essential, because the entire investigation comes down to *which layer to blame*:

1. **LiteRT-LM** (this repository, open source). The LLM engine: it owns the tokenizer, the KV cache, the sampling loop, and the per-token orchestration ("fill the input tensors, run the model, sample the next token, repeat"). It does not talk to the GPU directly.
2. **LiteRT** (formerly TensorFlow Lite, open source). The model runtime: it loads the `.litertlm`/`.tflite` model, exposes the `CompiledModel` API that LiteRT-LM calls, manages tensor buffers, and hands the actual neural-network graph to an *accelerator*.
3. **ML Drift delegate** (source visible in the build tree, but shipped pre-built inside the accelerator dylibs). Glue code between LiteRT and the GPU engine: it decides when to upload/convert tensors, when to submit work, and how to wait for results.
4. **ML Drift core** (closed source; Google-internal). The GPU inference engine proper: it turns the neural-network graph into a sequence of GPU *kernels* (small GPU programs — one matrix multiply, one normalization, etc.), generates their shader code, and encodes them into GPU command streams. It has two backends on macOS:
   - a **direct Metal** backend (`libLiteRtMetalAccelerator.dylib`), and
   - a **WebGPU** backend (`libLiteRtWebGpuAccelerator.dylib`) that goes through **Dawn** — Google's WebGPU implementation, the same one inside Chrome — which translates WebGPU calls into Metal underneath.
5. **Apple's Metal driver and the GPU itself.**

The pip wheel (`pip install litert-lm`) ships only the Dawn/WebGPU path. Chrome uses the Dawn path by construction. The direct-Metal path exists in the repo's prebuilt dylibs and can be selected at runtime with `DYLD_LIBRARY_PATH` (the documented Bazel flag for choosing it is a silent no-op — a real but separate bug, see §14, W7).

## 2. How a language model spends its time, and why memory bandwidth is supposed to rule

Answering a prompt has two phases with completely different characters:

- **Prefill** processes the whole prompt at once. Hundreds of tokens flow through the model together, so every GPU kernel operates on a fat batch of data. There is lots of arithmetic per byte fetched; the GPU's compute units stay busy. Prefill determines *time to first token*.
- **Decode** generates the answer one token at a time. Each token depends on the previous one, so there is nothing to batch. To produce a single token, the GPU must read **every weight in the model once** (for a 4-billion-parameter model at 4-bit quantization, about 2.3–2.5 GB) and does only ~2 arithmetic operations per byte read. Decode determines *tokens per second* — the speed you watch while text streams out.

Because decode reads the whole model per token and computes almost nothing, the textbook model of its speed is: `tokens/second ≈ memory bandwidth ÷ bytes per token`. An Apple M1 Max moves ~348 GB/s in practice; an M3 Ultra moves ~737 GB/s [measured, `gpu_probe` streaming test]. The M3 Ultra should therefore decode roughly **2× faster**. It also has 2.5× the GPU cores (80 vs 32), so nothing on the spec sheet suggests it could be *slower*.

## 3. The problem

It was slower. Same pip wheel, same model file (`Qwen3-4B`, 4-bit), same command, no browser running [measured, 2026-08-07]:

| Qwen3-4B, batch 1 | M1 Max | M3 Ultra | ratio |
|---|---:|---:|---:|
| Prefill | 604 tok/s | 1,845 tok/s | **3.05×** — scales beautifully |
| Decode | 52.4 tok/s | 48.7 tok/s | **0.93×** — the big machine *loses* |

The pattern held across three model architectures (Gemma 4 2B, Qwen3-4B, Gemma 4 E4B) and both GPU backends. This matters beyond curiosity: Chrome's Built-In AI ships on this stack, so on Macs, buying a bigger GPU does nothing for the experience Chrome can deliver — and any hardware guidance based on decode throughput would not track silicon at all.

## 4. What was already known before this investigation (and one famous wrong answer)

A prior investigation (2026-08-07, `DECODE_PERFORMANCE_ANALYSIS.md`) had already established, by direct measurement:

- **The memory systems are healthy.** Both machines hit 85–87% of rated bandwidth on a pure streaming test (`gpu_probe.mm`, in the repo root).
- **Decode barely touches that bandwidth.** A deliberately bandwidth-hogging second process kept 96.6% of its throughput while decode ran on the M3 Ultra — decode was leaving the machine idle.
- An Instruments (Metal System Trace) capture on the M3 Ultra showed **~53,656 command buffers for ~4,608 tokens (≈11.6 per token)** and reported the GPU "≈6% busy."
- Eight hypotheses had been tested and refuted (wrong model-size accounting, dies not being fed, a sampler fast-path gate, fp16 dequantization, benchmark methodology, Chrome's process overhead, a rate limiter, and thermals).
- The prior investigation's **published conclusion — that Dawn's per-submit overhead was the bottleneck — had already been falsified** by its own follow-up: routing through the direct Metal backend instead of Dawn made decode ~9% *slower*. The report ended with an explicit warning: the CPU profile had been misread (the busiest *running* frames were blamed while the thread was actually *blocked*), and four confident wrong answers had already been produced.

So this investigation started with a well-characterized anomaly, a discredited leading theory, and one standing question: **what is the decode thread actually waiting for, and what emits the ~11.6 command buffers per token?**

---

# Part II — What we did, step by step

The investigation proceeded in eight steps over two days. Each step below states the question it was designed to answer, the method, the result, and what the result changed.

## 5. Step 1 — Read the decode path in the open source (2026-08-07)

**Question:** what does LiteRT-LM's code do, per token, that could emit GPU work?

**Method:** read `runtime/executor/llm_litert_compiled_model_executor.cc` (the per-token loop) and fan out over the LiteRT runtime and the visible ML Drift delegate source in the Bazel externals; disassemble the shipped `libLiteRtMetalAccelerator.dylib` where the source was closed, to confirm the visible source matches the shipped binary (it does at every point checked).

**Key findings** [source]:

- Per token, LiteRT-LM fills a few small input tensors (token id, position, attention mask, a cache parameter), calls `CompiledModel::RunAsync` on a "decode" signature, then samples the next token from the returned logits.
- `RunAsync`'s async request is **silently downgraded to synchronous** (`litert/runtime/compiled_model.cc:2194`): the Metal path's completion-event plumbing is dead code — the member that would carry the event (`post_dispatch_event_`) can only be assigned inside a branch that requires it to already be non-null (`gpu_backend_metal_litert.mm:254-278`). Every invoke therefore ends in a blocking wait.
- That blocking wait, in the default "Active" mode, is a **busy-spin**: the CPU burns a performance core in a `for` loop until the GPU finishes (`gpu_backend_metal.mm:175-208`). This is the ~14 ms of "blocked main thread" the old CPU profile saw — the thread wasn't waiting on 11 round trips; it was spinning while the GPU worked.
- The graph is chopped into command buffers by a **hard-coded constant**: `kFlushPeriodDuringDispatch = 256` — one Metal command buffer per 256 graph kernels (`gpu_backend_metal.mm:49`; confirmed as `mov w2, #0x100` in the dylib). No option, flag, or environment variable reaches it; the one hint API that could tune it returns `UnimplementedError` on Metal.
- Assorted per-token waste in the host path: a 32-**byte** parameter upload routed through a blocking GPU copy; tensor read-locks that create, commit and wait on an *empty* command buffer even for CPU-visible memory (`buffer_handler_metal.mm:82-89`); whole-buffer attention-mask rewrites; O(n²) token-history copies.
- The "mystery idle thread pool" from the old profile is solved: those are the WebGPU backend's *initialization-time* weight-upload and shader-compile workers, never used after startup. The Metal path has no thread pool at all.
- ML Drift core ships an **indirect-command-buffer replay path** (`InferenceContext::EncodeWithICB` — record the per-token GPU work once, replay it each token) with **zero call sites** — implemented but never wired up.

**What this changed:** we now knew the anatomy on paper, but paper doesn't say where the *time* goes. That required instrumentation.

## 6. Step 2 — Build a Metal interposer (`mtl_spy.mm`)

**Question:** how do you attribute every command buffer and every microsecond, given that the interesting layer is closed-source?

**Method:** a ~600-line dylib injected with `DYLD_INSERT_LIBRARIES` that hooks (swizzles) the Metal API itself, underneath all five stack layers. For every command buffer it records: creation/commit/completion wall times, **hardware GPU start/end timestamps**, every compute/blit encoder with its **dispatch count and kernel names** (captured at pipeline-creation time), the encoder's **dispatch type** (serial vs concurrent — this became decisive later), blit sizes, every blocking `waitUntilCompleted` with its duration and caller, and a **host backtrace at every commit** so each buffer is attributed to the exact code path that emitted it. Output is a JSONL event stream; two analyzers (`analyze_spy.py`, `analyze_token.py`) turn it into censuses, GPU-occupancy figures, and per-token microsecond timelines.

**Validation** [measured]: decode ran at 56.51 tok/s instrumented vs 57.07 uninstrumented — **~1% observer overhead**. The tool works on anything that isn't hardened-runtime signed: the repo binaries, Homebrew's Python (so the pip CLI), and Homebrew's llama.cpp.

## 7. Step 3 — Instrument decode on the M1 Max, all configurations (2026-08-07)

**Question:** what are the ~11.6 command buffers per token, and is the GPU idle or busy while they run?

**Method:** run the instrumented decode for four configurations — the repo binary on the direct-Metal backend, the repo binary on Dawn, the pip CLI (Dawn + its default GPU sampler), and a second model (gemma4-2b) — ~1,100–2,000 tokens each, then attribute every buffer by backtrace and kernel content.

**Result — the census** [measured]. Every configuration follows one formula:

> **command buffers per token = ceil(graph_kernels ÷ 256) + 2 tensor-conversion buffers + 1 input-upload buffer [+ ~4 sampler buffers on the pip path]**

| Configuration | tok/s | CBs/token | What they are |
|---|---:|---:|---|
| Repo binary · Metal · Qwen3-4B | 56.5 | 8 | 32 B upload (with a ~220 µs **blocking wait**) · input-convert · **4× 256-kernel graph chunks + 1× 70-kernel chunk** · output-convert |
| Repo binary · Dawn · Qwen3-4B | 62.7 | 8 | same 5 graph chunks · convert · fused staging |
| pip CLI · Dawn+GPU sampler · Qwen3-4B | ~57 | **12** | 5 graph chunks · convert · a 5-buffer GPU sampler stack · result readback |
| Repo binary · Metal · gemma4-2b | 67.6 | 9 | 6 graph chunks (1,288 kernels) · 2 converts · upload |

So the Qwen3-4B decode graph is **1,094 kernels per token** (4×256+70) — about 30 kernels per transformer layer — and the pip CLI's 12 buffers/token matches the 11.6 from the original Instruments trace, closing that question. (The pip CLI engages a GPU sampling kernel stack; the repo binary silently samples on CPU — an entry-point inconsistency worth fixing but not the main event.)

**Result — the occupancy, and the first big surprise** [measured]:

| M1 Max configuration | wall ms/token | GPU busy | GPU ms/token | host-serial ms/token |
|---|---:|---:|---:|---:|
| Metal | 17.76 | **85.3%** | 15.17 | 2.60 |
| Dawn | 15.98 | **87.8%** | 14.01 | 1.97 |
| pip (Dawn+sampler) | ~17.6 | **98.4%** | ~17.3 | ~0.3–1 |

**The GPU is not idle — it is busy 85–98% of the time.** The prior narrative ("the GPU sits ~94% idle waiting for the host") is false on this machine. The command buffers pipeline properly (graph-chunk commits do not wait for the previous chunk to finish; there is exactly *one* blocking wait per token, on the 32-byte upload). Decode on the M1 Max is **GPU-execution-bound**: 15.2 ms of GPU time to stream 2.3 GB is an effective ~152 GB/s — only **44%** of what the machine can stream. The kernels themselves are the problem; and the Dawn-vs-Metal 9% difference is simply that Dawn's generated kernels are slightly faster — same structure, same counts.

**What this changed:** the question stopped being "why is the host slow?" and became "why do these kernels waste half the memory bus — and does that get *worse* on a bigger GPU?" Answering that required the second machine, plus an honest definition of "how fast should this be?"

## 8. Step 4 — Define and measure the ceiling (2026-08-08, M1 Max)

**Question:** what is the *achievable* decode speed on this exact hardware and model — not from a spec sheet, not from a published table, but measured?

**Method:** run **llama.cpp** — the de-facto best-tuned open-source Metal engine — on the *same machine, same model family, same quantization* (`Qwen3-4B` Q4_K_M, 2.32 GiB): `llama-bench -p 256 -n 256 -r 3`, browsers closed.

**Why this step exists — a cautionary tale worth recording.** The first version of the fix plan quoted ceiling figures from a consumer-hardware dataset (96 tok/s for M1 Max, 197 for M3 Ultra). Challenged to cite the source, the arithmetic gave it away: 96 × (819/400) = 196.6 ≈ "197" — the M3 Ultra cell was the M1 Max cell **scaled by the bandwidth ratio**, i.e., an extrapolation, not a measurement. A regression across that whole table confirmed it: fitting `time-per-token vs 1/bandwidth` yields a per-token overhead of ≈0 ms at R² ≈ 1.00 — physically impossible, and the signature of a table whose gaps were filled from bandwidth. A second attempt projected the M3 Ultra ceiling from the public llama.cpp Apple-silicon table (discussion #4167), which shows Ultras scaling only ~1.5× — also wrong, as Step 6 revealed, because that table is from a 2023 build. **Both shortcuts failed. The only ceiling that survived was the one measured locally.**

**Result** [measured]: `tg256 = 64.05 ± 0.37 tok/s` (decode), `pp256 = 882` (prefill), llama.cpp build `cb26014d9`.

**What this changed — the second big surprise:** LiteRT-LM's 57–63 tok/s on the identical model is **88–98% of the measured ceiling on the M1 Max**. On this machine, the "slow web stack" is nearly at parity with the best native engine. Whatever the defect is, it barely shows on a 32-core GPU. Both engines, note, sit at only ~45% of streaming bandwidth on this deep-narrow 4B model — the *physics* ceiling (~105–110 tok/s) is above both.

## 9. Step 5 — The M3 Ultra runs (2026-08-08; executed by Etienne per `RUNBOOK_M3U.md`)

**Question:** the decision point of the whole investigation. On the machine where the anomaly lives, is decode (a) host-bound — GPU substantially idle, submission/wait overhead dominating — or (b) GPU-execution-bound — GPU ~fully occupied, the kernel chain itself slow? Theory (a) is fixed in LiteRT-LM/LiteRT/delegate code; theory (b) can only be fixed inside ML Drift's kernels and encoding.

**Method:** the same instrumented pip-CLI decode (the exact configuration behind every historical M3 Ultra number), plus `llama-bench` for the local ceiling. Raw results in `data/m3-ultra/`.

**Result 1 — the measured ceiling** [measured]: `tg256 = 149.25 ± 0.90 tok/s` (pp256 = 2,535). llama.cpp scales this model **2.33×** from the M1 Max — *more* than the 2.05× bandwidth ratio, at an essentially constant fraction of each machine's streaming bandwidth (46% → 50%). The hardware is fully innocent: a well-built engine turns this workload into a bandwidth-proportional one. (This is also what falsified the #4167-based ~96 projection: the 2023-era table understates modern Ultra scaling.)

**Result 2 — the decomposition, which decided everything** [measured]:

- Decode ran at **47.8 tok/s** (20.9 ms/token), the familiar number.
- **The GPU was occupied ~100% of the decode window.** Host-side serial cost: **≈ 0.00 ms per token.** Submission fully pipelined (0% of commits waited on a prior buffer; 12 µs scheduling latency). Theory (a) is dead: nothing above the GPU contributes anything on this machine.
- The smoking gun: **the identical 256-kernel graph chunks — same buffers, same kernels, same model — average 4,612 µs of GPU time on the M3 Ultra versus 2,745 µs on the M1 Max.** The machine with 2.5× the cores and 2× the bandwidth executes the same kernel sequence **1.68× slower**. Per kernel: ~18.8 µs vs ~13.9 µs. In bandwidth terms: decode draws ~115 GB/s — **16%** of what the machine streams, where llama.cpp draws 50% on the same silicon.

| Qwen3-4B Q4 decode | M1 Max | M3 Ultra | scaling |
|---|---:|---:|---:|
| llama.cpp [measured] | 64.05 tok/s (46% of bus) | 149.25 tok/s (50% of bus) | **2.33×** |
| LiteRT-LM [measured] | 56.5–62.7 tok/s (44%) | 47.8–48.7 tok/s (**16%**) | **0.86×** |
| **ceiling ratio** | **0.88–0.98** | **0.32** | |

**What this changed:** the defect is precisely located *in kind* — it is inside GPU execution of the kernel chain, in ML Drift's territory — and precisely quantified: near-parity on small GPUs, two thirds of an Ultra thrown away. One question remained: *what about the chain* makes it collapse on a big GPU when llama.cpp's doesn't?

## 10. Step 6 — Dissect llama.cpp itself (2026-08-08, M1 Max)

**Question:** the obvious theory was "llama.cpp fuses aggressively — far fewer, fatter kernels." Is that actually true?

**Method:** point the same interposer at `llama-bench` and count.

**Result — the third big surprise** [measured]: llama.cpp launches **~725 kernels per token** (35 repetitions of a 1 + 69 + 655-dispatch command-buffer triplet). That is the *same order of magnitude* as ML Drift's 1,094. Raw kernel count does **not** separate a 149-tok/s engine from a 48-tok/s engine.

What *does* separate them, caught because the interposer records encoder dispatch types: **all 70 of llama.cpp's compute encoders are created with `MTLDispatchTypeConcurrent`**, while **every encoder in the ML Drift traces — on both the Metal and the Dawn backend — is a plain serial encoder.**

The distinction is fundamental to Metal:

- A **serial** compute encoder inserts an **implicit barrier after every dispatch**: the entire GPU must drain — every threadgroup of kernel N finished and retired — before kernel N+1's first threadgroup may start. ML Drift's decode is therefore **1,094 full-GPU drain-and-refill cycles per token**.
- A **concurrent** encoder inserts no implicit barriers; the engine places explicit ones only where the dataflow requires. Independent work (the Q, K and V projections; the two halves of the MLP) overlaps, and the number of *serialization points* per token collapses toward the graph's depth rather than its size.

---

# Part III — What it means

## 11. The mechanism, assembled end to end

1. Per token, ML Drift executes ~1,094 op-granular kernels, each behind an implicit full-GPU barrier [measured: serial encoders; dispatch counts].
2. Each barrier costs a drain-and-refill whose price **grows with the size of the GPU** [**inferred** — the one unproven link]: synchronizing across the M3 Ultra's two silicon dies and re-ramping threadgroups across 80 cores costs more than doing the same across 32 cores on one die, while the useful work per kernel stays constant (and kernels tuned for phone GPUs may not span 80 cores at all). Supporting evidence: the measured 1.68× same-chunk slowdown; an earlier `gpu_probe` result showing serial dependency chains on the M3 Ultra cap at one die's throughput while concurrent work reaches near-peak; and llama.cpp paying a similar launch count but few barriers — and scaling at 2.33×.
3. On the M1 Max each barrier is cheap, so the chain still reaches 44% of the bus and the machine looks nearly fine — **which is exactly why the defect stayed invisible until an Ultra-class machine was instrumented.**
4. Prefill never shows any of this because 256 prompt tokens ride every kernel: identical barriers, 256× the work amortizing them. That asymmetry — prefill scaling 3× while decode scales 0.9× — was the original mystery, and this is its complete explanation.

## 12. The one remaining inference, and the experiment that would close it

That the per-barrier cost specifically (rather than, say, kernel occupancy alone) accounts for the full 1.68× slowdown is inferred, not measured. The discriminating experiment is cheap: extend `gpu_probe.mm` to submit N dependent dispatches through (a) a serial encoder and (b) a concurrent encoder with explicit barriers, on both machines, and read the per-barrier cost directly off the slope. Predicted outcome if the mechanism is right: per-dispatch overhead in mode (a) substantially higher on the M3 Ultra than the M1 Max, and mode (b) closing most of the gap. This is the first item on the "nice to have" list in Part IV.

## 13. Every earlier contradiction, reconciled

The investigation's history is full of measurements that seemed to contradict each other. With the mechanism in hand, all of them turn out to have been correct simultaneously:

| Observation (and where it came from) | Resolution |
|---|---|
| Instruments said the M3U GPU was "6% busy" during decode; our interposer says ~100% | Different metrics, both true. Instruments counts *shader-active* time; the interposer counts *command-buffer-occupied* time. The gap between 6% and 100% **is the drain time between dependent kernels** — the finding itself, hiding in plain sight. |
| A bandwidth hog kept 96.6% of its throughput while decode ran | Decode draws ~115 GB/s (16%); there was nothing to take from it. |
| Decode's token time didn't move while the hog saturated the GPU | A latency-bound serial chain doesn't compete for throughput. |
| The CPU profile was full of Dawn mutex/bookkeeping frames | Busiest *running* frames on a thread whose dominant state was *blocked* (and later, busy-spinning). Dawn was bookkeeping, not bottlenecking — the original misattribution. |
| The direct-Metal backend was 9% slower than Dawn | Serialization identical on both; Dawn's WGSL→MSL kernel code generation just happens to beat ML Drift's handwritten Metal by ~9%. |
| Prefill scales 3.05× while decode scales 0.93× on identical binaries | Barriers amortized by 256-token batches in prefill; paid 1,094× per token in decode. |

## 14. The verdict, layer by layer

Stack order: **LiteRT-LM → LiteRT → ML Drift delegate → ML Drift core → (Metal | Dawn→Metal)**.

- **LiteRT-LM — exonerated for the scaling defect.** Host cost is ~2.6 ms/token on the M1 Max and ≈0.00 on the M3 Ultra [measured]. It still owns real secondary issues: the CPU-side sampling round trip, the 32-byte blocking upload, O(n²) token bookkeeping, two entry points disagreeing about GPU sampling, a `--speculative-decoding` flag that is a silent no-op (and hangs on one model), and a `--gpu_accelerator` build flag that does nothing.
- **LiteRT — exonerated**, with one defect worth fixing: `RunAsync` is silently downgraded to synchronous because no output event is ever attached [source]. Fixing it enables host/GPU overlap — worth ~10–15% on M1-class machines, ~nothing on Ultras where the host is already invisible.
- **Dawn / WebGPU — fully exonerated**, reversing the original investigation's conclusion. Same buffer structure, slightly *faster* kernels, perfectly pipelined submission, zero forced waits [measured]. One crucial *constraint* (not defect): WebGPU exposes no dispatch-concurrency control to the *application* — ordering is implicit and hazard-driven, and Dawn executes what the model requires. An implementation could itself overlap provably-independent dispatches, but a mostly-serial decode chain caps what that recovers. Remember this for the fix.
- **ML Drift delegate (glue) — minor waste, not the defect.** The 256-kernel flush split costs ~0.15 ms/token [measured — the original "11.6 command buffers!" observation turns out to be nearly free]; the Active-mode busy-spin burns a P-core without costing wall time; the dead event path blocks the async fix; read-locks commit-and-wait empty command buffers.
- **ML Drift core — this is where the bug lives.** Op-per-kernel graph lowering (1,094 dispatches/token) encoded into **serial encoders** — 1,094 implicit full-GPU barriers per token [measured]; identical chunks 1.68× slower on the wider GPU [measured]; 44% → 16% bandwidth efficiency exactly where llama.cpp holds 46–50% with a similar launch count and concurrent encoders [measured]; and the defect survives swapping the entire backend underneath it, which pins it to the one layer both backends share [measured]. Its own indirect-command-buffer replay path ships unwired [source].
- **Apple GPU / Metal driver — supplies the mechanism, takes no blame.** Per-barrier cost growing with GPU width appears to be platform physics; llama.cpp demonstrates on the same silicon that an engine simply doesn't have to pay it a thousand times per token.

## 15. The hypothesis graveyard — sixteen wrong or corrected answers

Preserved because the pattern repeated every time: plausible mechanism → circumstantial evidence → confident conclusion → falsified by one direct measurement.

| # | Hypothesis | Fate |
|---|---|---|
| 1–8 | *(Prior doc)* bandwidth shortfall; "effective parameter" size accounting; UltraFusion dies not fed; the GPU-sampler gate; fp16 dequantization; benchmark methodology; Chrome IPC; a rate limiter | All refuted 2026-08-07; all stayed refuted. |
| 9 | Dawn per-submit overhead is the bottleneck | Falsified by the backend A/B: Metal path 9% *slower*. |
| 10 | Decode is host-round-trip bound; GPU ~94% idle | Falsified by the M3U interposer run: ~100% occupied, host ≈ 0. |
| 11 | The ~11.6 command buffers per token are the cost | Measured at ~0.15 ms/token. A fingerprint, not a wound. |
| 12 | Ship the direct-Metal accelerator to fix it | See 9. |
| 13 | "Qwen takes the GPU-sampler fast path" (old §7.4) | Entry-point-dependent, not model-dependent [measured]. |
| 14 | Ceiling figures can be quoted from the consumer-hardware table (96/197) | The 197 is 96 × 819/400 — an extrapolation; the whole table fits a ≈0 ms floor at R² ≈ 1.00, the signature of bandwidth-smoothed data. |
| 15 | Ceiling can be projected from the public #4167 table (M3U ≈ 96) | Falsified by local measurement: 149.25. The 2023-build table understates modern Ultra scaling. |
| 16 | llama.cpp wins by fusing into far fewer kernels | It launches ~725/token vs 1,094 — comparable. It wins on *serialization points* (concurrent encoders + explicit barriers) and kernel width, not count. |

**Rules that fell out of this, worth keeping:** measure the ceiling on the machine in question, never quote it; distrust any cross-hardware table that fits a line too well; never trust a "GPU busy" number until the metric is named; when two backends share a symptom, the cause is in the layer they share; attribute time to what a thread *waits for*, not to its busiest running frames.

---

# Part IV — What to do next

Full detail, owners, and phase targets live in `IMPROVEMENT_PLAN.md`; this section is the self-contained summary.

## 16. The acceptance test

**Ceiling ratio ≥ 0.85** — LiteRT-LM decode ÷ same-machine, same-model llama.cpp — **on an Ultra-class Mac**, with decode throughput monotonically non-decreasing with GPU size. Today: 0.88–0.98 on M1 Max (already passing), **0.32 on M3 Ultra** (the test). In absolute terms: the M3 Ultra needs to go from 48 to ≥100 tok/s near-term, ~130–150 at parity.

## 17. The fix, in priority order

1. **W2 — ML Drift core (the decisive workstream; closed source, needs the ML Drift team).**
   One deployment fact frames every sub-item: **Chrome and the pip wheel run the WebGPU/Dawn backend — the direct-Metal backend is not what Chrome ships.** A Metal-path change therefore helps Metal-path embedders and validates the mechanism; it does not, by itself, move Chrome.
   a. **Fuse kernels** (~30 per transformer layer → ~6–8: QKV+RoPE, attention core, MLP, residual+norm). Fewer serialization points *and* fatter kernels, and it benefits **both** backends — this is the item that moves Chrome. WebGPU exposes no dispatch-concurrency control to the application (ordering is implicit and hazard-driven), so on that path the serialization can only be attacked at the graph level.
   b. **Direct-Metal path: switch serial → `MTLDispatchTypeConcurrent` encoders with explicit barriers** derived from the dependency information the engine already holds — exactly what llama.cpp does, no kernel rewrites required. Two distinct values: a real win for direct-Metal embedders, and **the cheapest decisive validation experiment** — one encoding change on the production workload; if M3 Ultra decode jumps, the fusion investment is de-risked before it is made. Does not help Chrome directly. [mechanism measured; magnitude inferred — §12's experiment at full scale]
   c. **Dawn-internal relaxation (bounded, optional):** Dawn could legally realize WebGPU's ordering semantics with concurrent encoders + scoped barriers from its existing usage tracking, overlapping only provably-independent dispatches (QKV, MLP halves). Capped upside on a mostly-serial chain; consider only after fusion.
   d. Occupancy-tune kernel grids for 80-core GPUs (current tuning targets phones).
   e. **Demoted:** the shipped-but-unwired `EncodeWithICB` replay path — indirect command buffers replay *encoding*, not execution, and the M3 Ultra measurement shows encoding is already free (host ≈ 0.00 ms/token). It does not address this defect.
   Expected outcome: M3 Ultra ~100–140 tok/s [inferred from the measured 16% → 50% efficiency gap].
2. **W3 — Make async real (delegate + LiteRT; small, contained).** Initialize the dead `post_dispatch_event_` path so invokes signal an `MTLSharedEvent` instead of busy-spinning; let `RunAsync` be async; double-buffer inputs so token N+1's CPU prep overlaps token N's GPU work. Worth ~10–15% on M1-class machines; frees a P-core everywhere; ~no effect on Ultras.
3. **W1 — Open-source hygiene (LiteRT-LM; can start today).** Batch the 32-byte parameter write instead of a blocking descriptor upload; make token bookkeeping O(1); fix the silent no-op `--gpu_accelerator` flag and the broken `--speculative-decoding` flag; unify the sampler choice across entry points.
4. **W5 — Speculative decoding (after W1's flag fixes).** K draft tokens verified in one pass divides the per-token barrier count by ~K and multiplies everything above by 1.5–2.5×. Currently a silent no-op.
5. **W7 — A regression harness so this never regresses silently.** Per-commit decode tok/s, command-buffers/token, GPU-occupancy, and ceiling ratio vs same-machine llama.cpp, on an M1-class *and an Ultra-class* Mac. The Ultra is mandatory: every failure mode in this story is invisible on small GPUs.
6. **Explicitly deprioritized, with the measurements that justify it:** reducing command-buffer count (~0.15 ms/token); any Dawn-side work (exonerated); recommending faster GPUs to users (0.86× scaling until W2 lands).

## 18. Immediate actions

- **File the ML Drift ask.** The evidence pack is §9–§11 + §14 of this document: same chunks 1.68× slower on the bigger GPU, 16% vs 50% bandwidth efficiency against llama.cpp on identical silicon, serial-vs-concurrent encoders measured, and the WebGPU/fusion constraint spelled out. The one-sentence version: *on identical hardware and an identical model, the kernel chain gets 16% of the bandwidth llama.cpp gets 50% of, the deficit is entirely inside GPU execution of ~1,100 serially-encoded launches, it grows with GPU size — and since Chrome runs the WebGPU path, where the application controls no dispatch concurrency, kernel fusion is the fix that moves Chrome.*
- **Land W1** as ordinary LiteRT-LM PRs.
- **Run the §12 discriminating experiment** (serial-vs-concurrent `gpu_probe` extension, both machines) to convert the last inference into a measurement before the vendor conversation, if time permits.
- **Keep the ceiling honest**: re-run `llama-bench` whenever llama.cpp or the model changes; never quote a ceiling that wasn't measured on the machine in question.

## 19. Reproduction manifest

Everything is reproducible from this directory:

| What | Command / file | Raw data |
|---|---|---|
| Interposer | `mtl_spy.mm` — build: `clang++ -dynamiclib -std=c++17 -ObjC++ -fno-objc-arc -O1 mtl_spy.mm -framework Metal -framework Foundation -o mtl_spy.dylib` | — |
| Instrumented decode (any Mac) | `MTL_SPY_OUT=out.jsonl DYLD_INSERT_LIBRARIES=$PWD/mtl_spy.dylib DYLD_LIBRARY_PATH=$PWD/accel/metal ./build/litert_lm_main.metal --model_path=$PWD/models/qwen3_4b_mixed_int4.litertlm --backend=gpu --benchmark --input_prompt="Write a detailed technical essay about memory bandwidth."` (swap `accel/webgpu` + `.webgpu` for Dawn; prepend the same env to `litert-lm benchmark …` for the pip path) | `data/m1-max/*.jsonl.gz` (M1 Max), `data/m3-ultra/` (M3 Ultra) |
| Analysis | `python3 analyze_spy.py out.jsonl` · `python3 analyze_token.py out.jsonl` | — |
| Ceiling | `llama-bench -m models/qwen3-4b-q4_k_m.gguf -p 256 -n 256 -r 3` | `llama_bench.txt` in each results dir |
| llama.cpp dissection | same interposer env on `llama-bench -p 32 -n 32 -r 1` | scratch runs, 2026-08-08 |
| Hardware characterization | `../gpu_probe.mm` (streaming bandwidth, round-trip costs, serial-chain tax, `--hog`) | prior doc §6 |
| Second-machine protocol | `RUNBOOK_M3U.md` (executed 2026-08-08) | `data/m3-ultra/` |

Key source/binary references: `gpu_backend_metal.mm:49` (flush=256), `:175-208` (busy-spin), `:544` (hint unimplemented on Metal); `gpu_backend_metal_litert.mm:254-278` (dead event path); `buffer_handler_metal.mm:82-89` (empty-command-buffer read locks); `litert/runtime/compiled_model.cc:2194` (async downgrade); `runtime/executor/llm_litert_compiled_model_executor.cc` (per-token host path); `libLiteRtMetalAccelerator.dylib` disassembly (`EncodeWithCommandQueue`, unwired `EncodeWithICB`).
