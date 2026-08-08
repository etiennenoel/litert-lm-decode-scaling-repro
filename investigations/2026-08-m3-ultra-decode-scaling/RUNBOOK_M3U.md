> **STATUS: executed 2026-08-08.** Results in `results/m3u-2026-08-08/`; verdict in
> `INVESTIGATION.md` (per-kernel-floor branch confirmed: ~100% GPU busy, host ≈ 0,
> chunks 1.68× slower than M1 Max; measured ceiling 149.25 ± 0.90 tok/s). Steps 3–4
> (litert_lm_main variants) were skipped on the M3U because the `build/` binaries did not
> sync; the pip run — the configuration behind every historical M3U number — was the
> decisive one and succeeded.

# M3 Ultra runbook — W0 verification + measured ceiling

Everything below runs on the **M3 Ultra** except step 0. Total time ≈ 25–30 min, mostly
unattended. Goal: (a) decompose the M3U's 20.5 ms/token with the interposer to decide
whether decode is per-kernel-floor bound or host/submission bound, and (b) replace the
*projected* llama.cpp ceiling (~96 tok/s) with a measured one.

## 0. On the M1 Max — ship the kit (~5 GB; adjust the hostname)

```bash
rsync -avh --exclude 'models/gemma*' --exclude 'results' --exclude '.venv' \
  ~/Development/open-source/LiteRT-LM/decode-perf/  <m3ultra-host>:~/decode-perf/
```

## 1. Preconditions

```bash
cd ~/decode-perf
R=~/m3u-results; mkdir -p $R
pgrep -l "Google Chrome|Safari|firefox|Electron" || echo "OK — no GPU clients"
```
Quit anything that shows up. Keep the machine otherwise idle for the runs.

## 2. Build the interposer (5 s)

```bash
clang++ -dynamiclib -std=c++17 -ObjC++ -fno-objc-arc -O1 mtl_spy.mm \
  -framework Metal -framework Foundation -o mtl_spy.dylib
```

## 3. Instrumented decode — Metal accelerator (~1 min)

```bash
MTL_SPY_OUT=$R/qwen_metal.jsonl DYLD_INSERT_LIBRARIES=$PWD/mtl_spy.dylib \
DYLD_LIBRARY_PATH=$PWD/accel/metal ./build/litert_lm_main.metal \
  --model_path=$PWD/models/qwen3_4b_mixed_int4.litertlm --backend=gpu --benchmark \
  --input_prompt="Write a detailed technical essay about memory bandwidth." \
  > $R/qwen_metal.stdout 2>&1

grep -E "RegisterAccelerator: .*GPU Metal|Prefill Speed|Decode Speed" $R/qwen_metal.stdout
```
The `RegisterAccelerator … GPU Metal` line must appear — it proves which backend ran.

If the copied binaries refuse to launch (signature complaint), ad-hoc re-sign and retry:
```bash
codesign -f -s - build/litert_lm_main.* accel/*/*.dylib mtl_spy.dylib
```

## 4. Instrumented decode — WebGPU/Dawn (~1 min)

```bash
MTL_SPY_OUT=$R/qwen_webgpu.jsonl DYLD_INSERT_LIBRARIES=$PWD/mtl_spy.dylib \
DYLD_LIBRARY_PATH=$PWD/accel/webgpu ./build/litert_lm_main.webgpu \
  --model_path=$PWD/models/qwen3_4b_mixed_int4.litertlm --backend=gpu --benchmark \
  --input_prompt="Write a detailed technical essay about memory bandwidth." \
  > $R/qwen_webgpu.stdout 2>&1

grep -E "RegisterAccelerator: .*GPU WebGPU|Prefill Speed|Decode Speed" $R/qwen_webgpu.stdout
```

## 5. Instrumented pip CLI — the config every original M3U number used (~2 min)

Works only if the venv's Python is not hardened-runtime signed:
```bash
codesign -dv "$(readlink -f ~/litertlm-env/bin/python3)" 2>&1 | grep flags
```
- `flags=0x2(adhoc)` (Homebrew) → proceed.
- `0x10000(runtime)` (python.org) → DYLD is stripped; either skip this step, or
  `brew install python@3.13 && /opt/homebrew/bin/python3.13 -m venv ~/litertlm-hb && ~/litertlm-hb/bin/pip install -U litert-lm` and use that venv instead.

```bash
MTL_SPY_OUT=$R/qwen_pip.jsonl DYLD_INSERT_LIBRARIES=$PWD/mtl_spy.dylib \
~/litertlm-env/bin/litert-lm benchmark models/qwen3_4b_mixed_int4.litertlm \
  --backend gpu -p 64 -d 256 --runs 1 --skip-warmup > $R/qwen_pip.stdout 2>&1

grep -c '"ev":"commit"' $R/qwen_pip.jsonl   # nonzero = the spy engaged
```

## 6. Measured llama.cpp ceiling (~5 min incl. install)

```bash
brew install llama.cpp
llama-bench -m models/qwen3-4b-q4_k_m.gguf -p 256 -n 256 -r 3 | tee $R/llama_bench.txt
```

## 7. Analyze and package

```bash
for v in metal webgpu pip; do
  [ -f $R/qwen_$v.jsonl ] || continue
  python3 analyze_spy.py   $R/qwen_$v.jsonl  > $R/analysis_$v.txt
  python3 analyze_token.py $R/qwen_$v.jsonl >> $R/analysis_$v.txt
done
tar czf ~/m3u-results.tgz -C ~ m3u-results
```

Bring `~/m3u-results.tgz` back (drop it in `decode-perf/results/` on the M1 Max), or just
paste the three `analysis_*.txt`, `llama_bench.txt`, and the Speed/RegisterAccelerator lines.

## How to read it (decision rule)

In each `analysis_*.txt`:

- **"GPU busy in window" ≥ ~70%** and token GPU busy ≈ 14–18 ms → the per-kernel
  turnaround floor is confirmed on the M3U; kernel fusion (plan W2) is the whole game and
  submission work stays deprioritized.
- **GPU busy ≤ ~40%** with a large "token GPU idle" figure → the M3U is host/submission
  bound after all; plan W3 (real async) and per-submission costs re-rank upward.
- Compare "buffers per token" (M1 Max: 8 native / 12 pip) and the per-buffer means
  (M1 Max: encode ~230 µs, sched ~35 µs, complete-handler ~145 µs) — a large M3U delta in
  *sched* or *gpuEnd→handler* would point at submission latency scaling with the machine.
- `llama_bench.txt` tg256 replaces the projected ~96 in `IMPROVEMENT_PLAN.md` §1 and in
  the web-ai.studio gap card (`web-stack-gap.constant.ts`) — update `ceilingKind` to
  `'measured'`.
