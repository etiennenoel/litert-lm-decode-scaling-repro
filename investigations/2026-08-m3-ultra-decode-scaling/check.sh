#!/bin/bash
# check.sh — is the decode-scaling defect fixed on THIS machine?
#
# Measures, on the identical Qwen3-4B model at Q4:
#   1. llama.cpp decode throughput  -> the practical ceiling for this machine
#   2. LiteRT-LM decode throughput  -> the engine under test (Chrome's stack)
# and reports the CEILING RATIO (LiteRT-LM / llama.cpp).
#
#   PASS     ratio >= 0.85   practical parity — the defect is fixed here
#   PARTIAL  0.50 – 0.85     improved, not at parity
#   FAIL     ratio <  0.50   the defect is alive (M3 Ultra measured 0.32 on 2026-08-08)
#
# The defect only shows on large GPUs: M1-class Macs already score 0.88–0.98.
# The meaningful machine for this check is an Ultra-class Mac.
#
# Run it with no arguments — it asks what you want. Flags exist for automation/CI:
#   --full | --quick   run mode (full ~10 min, quick ~3 min smoke)
#   --diagnose | --no-diagnose
#                      a diagnosis additionally captures a Metal-level trace of the
#                      decode and prints its structure (kernels/token, GPU occupancy) —
#                      shows WHETHER a fix changed the encoding, not just the score
# Non-interactive with no flags (CI, piped stdin): full run, no diagnosis.
set -uo pipefail
# This check belongs to one investigation, but the venv, models, tools and results
# it uses are shared repository-root infrastructure (provisioned by ../../setup.sh).
cd "$(dirname "$0")/../.."

QUICK=""; DIAGNOSE=""
for arg in "$@"; do
  case "$arg" in
    --quick) QUICK=1 ;;
    --full) QUICK=0 ;;
    --diagnose) DIAGNOSE=1 ;;
    --no-diagnose) DIAGNOSE=0 ;;
    -h|--help) sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown flag: $arg (try --help)"; exit 2 ;;
  esac
done

# Anything not settled by a flag is asked interactively (when on a terminal), so the
# options are discoverable by just running the script. Defaults: full run, no diagnosis.
if [ -t 0 ]; then
  if [ -z "$QUICK" ]; then
    echo "How thorough should the measurement be?"
    echo "  [1] Full  — 256-token prefill/decode, 3 repetitions (~10 min; publishable)"
    echo "  [2] Quick — smoke run, single repetition (~3 min; approximate)"
    read -r -p "Choice [1]: " ANSWER
    [ "${ANSWER:-1}" = "2" ] && QUICK=1 || QUICK=0
  fi
  if [ -z "$DIAGNOSE" ]; then
    echo
    echo "Also capture a Metal-level trace of the decode? Adds ~1 min and shows the"
    echo "engine's structure (kernels/token, GPU occupancy, chunk timings) — useful to"
    echo "verify a candidate fix changed the encoding, not just the score."
    read -r -p "Capture diagnosis? [y/N]: " ANSWER
    case "${ANSWER:-n}" in y|Y|yes|YES) DIAGNOSE=1 ;; *) DIAGNOSE=0 ;; esac
  fi
  echo
fi
QUICK=${QUICK:-0}
DIAGNOSE=${DIAGNOSE:-0}

PASS_RATIO=0.85
PARTIAL_RATIO=0.50
LITERT_MODEL=models/qwen3_4b_mixed_int4.litertlm
GGUF_MODEL=models/qwen3-4b-q4_k_m.gguf

ok()   { printf "  \033[32m✓\033[0m %s\n" "$1"; }
warn() { printf "  \033[33m!\033[0m %s\n" "$1"; }
die()  { printf "  \033[31m✗\033[0m %s\n" "$1"; exit 1; }

echo "== Preflight =="
[ -f "$LITERT_MODEL" ] || die "missing $LITERT_MODEL — run ./setup.sh first"
[ -f "$GGUF_MODEL" ]   || die "missing $GGUF_MODEL — run ./setup.sh first"
[ -x .venv/bin/litert-lm ] || die "missing .venv — run ./setup.sh first"
command -v llama-bench >/dev/null || die "llama-bench not found — run ./setup.sh first"
CHIP=$(sysctl -n machdep.cpu.brand_string)
ok "machine: $CHIP, $(( $(sysctl -n hw.memsize) / 1073741824 )) GB"
HOGS=$(pgrep -l "Google Chrome|Safari|firefox|Electron" | head -3 || true)
if [ -n "$HOGS" ]; then
  warn "other GPU clients are running — results will be skewed low:"
  echo "$HOGS" | sed 's/^/      /'
else
  ok "no other GPU clients running"
fi

if [ "$QUICK" = 1 ]; then
  LB_ARGS="-p 64 -n 128 -r 1";  LT_ARGS="-p 64 -d 128 --runs 1 --skip-warmup"
  warn "quick mode: fewer tokens, single repetition — treat the number as approximate"
else
  LB_ARGS="-p 256 -n 256 -r 3"; LT_ARGS="-p 256 -d 256 --runs 3"
fi

STAMP=$(date +%Y%m%d-%H%M%S)
REPORT="results/check-$STAMP.md"
mkdir -p results

echo "== 1/2 · llama.cpp ceiling ($LB_ARGS) =="
LB_OUT="results/check-$STAMP-llamabench.txt"
llama-bench -m "$GGUF_MODEL" $LB_ARGS > "$LB_OUT" 2>&1 \
  || die "llama-bench failed — see $LB_OUT"
# Parse the markdown table: the tg row's throughput column reads "149.25 ± 0.90".
CEILING=$(grep -E '\| *tg[0-9]+ *\|' "$LB_OUT" | tail -1 | awk -F'|' '{print $(NF-1)}' | awk '{print $1}')
[ -n "$CEILING" ] || die "could not parse llama-bench output — see $LB_OUT"
ok "llama.cpp decode: $CEILING tok/s"

echo "== 2/2 · LiteRT-LM ($LT_ARGS) =="
LT_OUT="results/check-$STAMP-litertlm.txt"
./.venv/bin/litert-lm benchmark "$LITERT_MODEL" --backend gpu $LT_ARGS > "$LT_OUT" 2>&1 \
  || die "litert-lm benchmark failed — see $LT_OUT"
# The CLI prints one results block per run; the last one is post-warmup steady state.
ENGINE=$(grep "Decode speed" "$LT_OUT" | tail -1 | awk '{print $3}')
PREFILL=$(grep "Prefill speed" "$LT_OUT" | tail -1 | awk '{print $3}')
[ -n "$ENGINE" ] || die "could not parse litert-lm output — see $LT_OUT"
ok "LiteRT-LM decode: $ENGINE tok/s (prefill $PREFILL)"

RATIO=$(python3 -c "print(f'{$ENGINE/$CEILING:.2f}')")
VERDICT=$(python3 - "$RATIO" <<'EOF'
import sys
r = float(sys.argv[1])
print("PASS" if r >= 0.85 else "PARTIAL" if r >= 0.50 else "FAIL")
EOF
)

echo
echo "=============================================================="
printf "  llama.cpp ceiling : %8s tok/s\n" "$CEILING"
printf "  LiteRT-LM         : %8s tok/s\n" "$ENGINE"
printf "  CEILING RATIO     : %8s   (pass >= $PASS_RATIO)\n" "$RATIO"
case "$VERDICT" in
  PASS)    printf "  VERDICT           : \033[32mPASS — the defect is fixed on this machine\033[0m\n" ;;
  PARTIAL) printf "  VERDICT           : \033[33mPARTIAL — improved, not at parity\033[0m\n" ;;
  FAIL)    printf "  VERDICT           : \033[31mFAIL — the defect is alive on this machine\033[0m\n" ;;
esac
echo "=============================================================="
echo "  Reference points (2026-08-08): M1 Max 0.88–0.98 · M3 Ultra 0.32"
echo "  Note: M1-class Macs pass even with the defect present — the"
echo "  meaningful machine for this check is an Ultra-class Mac."

{
  echo "# check.sh report — $STAMP"
  echo
  echo "- machine: $CHIP"
  echo "- mode: $([ "$QUICK" = 1 ] && echo quick || echo full)"
  echo "- llama.cpp ceiling: **$CEILING tok/s** ($LB_ARGS)"
  echo "- LiteRT-LM: **$ENGINE tok/s** (prefill $PREFILL; $LT_ARGS)"
  echo "- ceiling ratio: **$RATIO** → **$VERDICT**"
} > "$REPORT"

if [ "$DIAGNOSE" = 1 ]; then
  echo
  echo "== Diagnosis · Metal-level trace of LiteRT-LM decode =="
  [ -f tools/mtl_spy.dylib ] || die "tools/mtl_spy.dylib missing — run ./setup.sh"
  if codesign -dv "$(readlink -f .venv/bin/python3)" 2>&1 | grep -q "runtime"; then
    die "venv python is hardened-runtime signed; DYLD injection is stripped. Recreate .venv with Homebrew python."
  fi
  DIAG="results/check-$STAMP-trace.jsonl"
  MTL_SPY_OUT="$DIAG" DYLD_INSERT_LIBRARIES="$PWD/tools/mtl_spy.dylib" \
    ./.venv/bin/litert-lm benchmark "$LITERT_MODEL" --backend gpu \
    -p 64 -d 256 --runs 1 --skip-warmup > "results/check-$STAMP-trace.stdout" 2>&1 \
    || die "instrumented run failed"
  grep -c '"ev":"commit"' "$DIAG" >/dev/null || die "trace is empty — injection did not engage"
  DIAG_TXT="results/check-$STAMP-trace-analysis.txt"
  python3 tools/analyze_spy.py "$DIAG" > "$DIAG_TXT" 2>&1
  echo "  --- decode structure (full analysis: $DIAG_TXT) ---"
  grep -E "buffers per token|GPU busy in window" "$DIAG_TXT" | sed 's/^/  /'
  sed -n '/buffer signatures/,/^$/p' "$DIAG_TXT" | head -8 | sed 's/^/  /'
  echo
  echo "  How to read this against the 2026-08-08 baseline:"
  echo "   - ~12 buffers/token with 256-dispatch chunks  -> graph still unfused, serial-encoded"
  echo "   - chunk GPU time (M3 Ultra baseline 4,612 us; M1 Max 2,745 us) -> lower on a"
  echo "     bigger GPU means the serialization fix landed"
  echo "   - GPU busy ~100% with a low ceiling ratio     -> still kernel-chain-bound"
  {
    echo
    echo "## diagnosis"
    echo '```'
    grep -E "buffers per token|GPU busy in window" "$DIAG_TXT"
    echo '```'
  } >> "$REPORT"
fi

echo
ok "report written to $REPORT"
