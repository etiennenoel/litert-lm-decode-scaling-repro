# LiteRT-LM performance investigations — reproducible

Self-contained, reproducible performance investigations of the on-device LLM stack
behind Chrome's Built-In AI on macOS (**LiteRT-LM → LiteRT → ML Drift → Metal / Dawn**).

Each investigation is a folder under [`investigations/`](investigations/) containing the
same five things:

1. a **README.md** — the findings at a glance (start there),
2. an **INVESTIGATION.md** — the complete report, written for a reader with no prior
   context (background → what was done, step by step → mechanism → verdict → next steps),
3. the **raw measurement data** (`data/`) so every figure can be re-derived without
   hardware,
4. a **REPRODUCE.md** with copy-pasteable commands for every key figure, and
5. a **check.sh** — run it on your machine and it answers *"is this defect fixed here?"*
   with PASS / PARTIAL / FAIL.

## Investigations

| Investigation | One-line finding | Status |
|---|---|---|
| [**2026-08 · Decode does not scale to the M3 Ultra**](investigations/2026-08-m3-ultra-decode-scaling/) | Batch-1 decode gets *slower* on bigger Apple GPUs: ML Drift encodes ~1,100 kernels/token into serial Metal encoders (an implicit whole-GPU barrier each), while llama.cpp scales 2.33× on the same machines with concurrent encoders. Fix belongs in ML Drift core — kernel fusion is the item that moves Chrome's WebGPU path. | Root cause measured; fix pending — [`check.sh`](investigations/2026-08-m3-ultra-decode-scaling/check.sh) verifies |

→ For any investigation, **read its `README.md` first**; it links everything else.

## Quick start

Requirements: an Apple-silicon Mac, [Homebrew](https://brew.sh), Python ≥ 3.10, ~6 GB of
disk for models. Quit browsers and other GPU apps before benchmarking — a resident
browser measurably skews results.

```bash
./setup.sh    # one-time shared setup: llama.cpp, a Python venv with litert-lm,
              # the benchmark models, and the Metal probe          (~10 min first time)

./investigations/2026-08-m3-ultra-decode-scaling/check.sh
              # then run the check of the investigation you care about — it asks
              # its own questions (run mode, diagnosis); flags exist for CI
```

## Shared infrastructure (repository root)

```
setup.sh        one-time setup used by every investigation
tools/
  mtl_spy.mm    Metal interposer (DYLD_INSERT_LIBRARIES): logs every command buffer
                with hardware GPU timestamps, kernel names, encoder dispatch types,
                blocking waits, and commit backtraces — ~1% overhead
  analyze_spy.py    trace census: buffers/token, GPU occupancy, serialization stats
  analyze_token.py  per-token microsecond timelines and wait attribution
models/         downloaded by setup.sh (git-ignored)
results/        check.sh reports and traces land here (git-ignored)
```

The interposer and analyzers are investigation-agnostic: they work on anything that
speaks Metal and isn't hardened-runtime signed (LiteRT-LM, the pip CLI, llama.cpp, …),
which is what makes cross-engine comparisons on identical hardware possible.

## Method, in one paragraph

Every investigation here follows the same discipline: define the **ceiling** as the best
engine measured locally on the *same machine, same model, same quantization* (never a
spec sheet, never a published table); instrument at the **Metal layer**, beneath every
framework, so closed-source layers can't hide; tag every claim **measured / source /
inferred**; and keep the falsified hypotheses in the report — the graveyard is half the
value.
