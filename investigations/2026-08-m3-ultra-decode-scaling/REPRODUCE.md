# Reproducing every key figure

All commands run from the **repository root** (two levels up), after `./setup.sh`.
Quit browsers and other GPU apps first — a resident Chrome costs ~19% of streaming
bandwidth on an M1 Max and skews everything.

Which figure each step reproduces refers to `INVESTIGATION.md` (§ numbers).

## 1. The headline: engine vs ceiling on this machine (§9 table)

```bash
investigations/2026-08-m3-ultra-decode-scaling/check.sh    # or --quick for a smoke run
```

Expected today: ceiling ratio ≈ 0.9 on M1-class Macs, ≈ 0.32 on an M3 Ultra.

## 2. The measured ceiling by itself (§8, §9)

```bash
llama-bench -m models/qwen3-4b-q4_k_m.gguf -p 256 -n 256 -r 3
```

2026-08-08 reference: `tg256 = 64.05 ± 0.37` (M1 Max), `149.25 ± 0.90` (M3 Ultra),
build `cb26014d9`. Re-measure whenever llama.cpp updates; never quote a ceiling that
wasn't produced on the machine in question.

## 3. The instrumented decode: buffers/token, GPU occupancy, chunk times (§7, §9)

The interposer rides `DYLD_INSERT_LIBRARIES`, so the venv python must not be
hardened-runtime signed (Homebrew python is fine; `setup.sh` warns otherwise).

```bash
MTL_SPY_OUT=results/trace.jsonl DYLD_INSERT_LIBRARIES=$PWD/tools/mtl_spy.dylib \
  ./.venv/bin/litert-lm benchmark models/qwen3_4b_mixed_int4.litertlm \
  --backend gpu -p 64 -d 256 --runs 1 --skip-warmup

python3 tools/analyze_spy.py  results/trace.jsonl
python3 tools/analyze_token.py results/trace.jsonl
```

What to look for, with the 2026-08-08 reference values:

- **`buffers per token ≈ 12`** — 4× `compute:256` chunks + 1× `compute:70` (the
  1,094-kernel decode graph, split every 256 kernels by a hard-coded constant) +
  conversions + a 5-buffer GPU-sampler stack + readback.
- **`GPU busy in window`** — 98% (M1 Max) / ~100% (M3 Ultra). The GPU is *occupied*,
  not idle; the deficit is inside kernel execution.
- **mean GPU µs of the `compute:256` signature** — 2,745 (M1 Max) vs 4,612 (M3 Ultra).
  The same work, 1.68× slower on the bigger GPU: the core anomaly in one number.
- `analyze_token.py`'s **"token GPU idle"** — ≈ 0 ms on the M3 Ultra: the host
  contributes nothing there.

## 4. The llama.cpp dissection: launch count and encoder type (§10)

```bash
MTL_SPY_OUT=results/llama-trace.jsonl DYLD_INSERT_LIBRARIES=$PWD/tools/mtl_spy.dylib \
  llama-bench -m models/qwen3-4b-q4_k_m.gguf -p 32 -n 32 -r 1

python3 - <<'EOF'
import json
from collections import Counter
kinds, disp = Counter(), Counter()
for line in open('results/llama-trace.jsonl'):
    if '"ev":"commit"' not in line: continue
    e = json.loads(line)
    for enc in e.get('encs') or []:
        kinds[enc.get('kind')] += 1
    disp[sum(enc.get('n', 0) for enc in e.get('encs') or [])] += 1
print('encoder kinds:', dict(kinds))
print('dispatches-per-command-buffer histogram:', dict(sorted(disp.items())))
EOF
```

2026-08-08 reference: **every compute encoder is `compute-concurrent`**
(`MTLDispatchTypeConcurrent`), and the per-token structure is a 1 + 69 + 655-dispatch
triplet ≈ **725 launches/token** — similar count to ML Drift's 1,094, opposite
serialization. This is the measurement that shifted the diagnosis from "too many
kernels" to "too many serialization points".

## 5. Re-analyzing the archived traces (no hardware needed)

Every figure in §7 and §9 of `INVESTIGATION.md` can be recomputed from
`data/m1-max/` and `data/m3-ultra/` with the same two analyzer scripts — see the
folder `README.md` for the two-line recipe.

## 6. What this repo deliberately does not cover

The Metal-vs-Dawn backend A/B (which exonerated Dawn) requires building `litert_lm_main`
from the LiteRT-LM source tree and staging accelerator dylibs on `DYLD_LIBRARY_PATH`.
The method and results live in the LiteRT-LM repository under `decode-perf/`
(`COMMAND_BUFFER_ATTRIBUTION.md` §5.4 of the original analysis); its conclusion —
identical buffer structure on both backends, Dawn's kernels ~9% faster — is folded into
`INVESTIGATION.md` §7.
