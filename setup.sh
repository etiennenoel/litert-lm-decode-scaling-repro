#!/bin/bash
# setup.sh — one-time setup for the decode-scaling repro.
# Installs: llama.cpp (Homebrew), a Python venv with the litert-lm CLI, the two model
# files (LiteRT-LM and GGUF flavors of the SAME model), and builds the Metal probe.
set -euo pipefail
cd "$(dirname "$0")"

ok()   { printf "  \033[32m✓\033[0m %s\n" "$1"; }
warn() { printf "  \033[33m!\033[0m %s\n" "$1"; }
die()  { printf "  \033[31m✗\033[0m %s\n" "$1"; exit 1; }

echo "== Preflight =="
[ "$(uname)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ] \
  || die "This repro targets Apple-silicon macOS."
ok "Apple silicon macOS"
command -v brew >/dev/null || die "Homebrew is required: https://brew.sh"
ok "Homebrew present"
command -v clang++ >/dev/null || die "Xcode Command Line Tools required: xcode-select --install"
ok "clang++ present"

echo "== llama.cpp (the measured ceiling) =="
if command -v llama-bench >/dev/null; then
  ok "llama-bench already installed ($(llama-bench --version 2>/dev/null | head -1 || echo version unknown))"
else
  brew install llama.cpp
  ok "installed llama.cpp"
fi

echo "== Python venv with litert-lm (the engine under test) =="
PYVER=$(python3 -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' \
  || die "python3 >= 3.10 required (found $PYVER). Try: brew install python@3.13"
if [ ! -x .venv/bin/litert-lm ]; then
  python3 -m venv .venv
  ./.venv/bin/pip install --quiet --upgrade pip litert-lm
fi
ok "litert-lm $(./.venv/bin/litert-lm --version 2>/dev/null || echo installed) in .venv"
# --diagnose injects a dylib into this python; hardened-runtime builds (python.org)
# strip DYLD variables. Homebrew python is fine.
if codesign -dv "$(readlink -f .venv/bin/python3)" 2>&1 | grep -q "runtime"; then
  warn "python3 is hardened-runtime signed: ./check.sh --diagnose will not work."
  warn "For diagnosis, recreate the venv with Homebrew python (brew install python@3.13)."
fi

echo "== Models (~5 GB total; resumable downloads) =="
mkdir -p models results
LITERT_MODEL=models/qwen3_4b_mixed_int4.litertlm
GGUF_MODEL=models/qwen3-4b-q4_k_m.gguf
if [ ! -f "$LITERT_MODEL" ]; then
  echo "  downloading Qwen3-4B (.litertlm, ~2.4 GB)..."
  curl -L -C - --progress-bar -o "$LITERT_MODEL" \
    "https://huggingface.co/litert-community/Qwen3-4B/resolve/main/qwen3_4b_mixed_int4.litertlm"
fi
ok "$LITERT_MODEL"
if [ ! -f "$GGUF_MODEL" ]; then
  echo "  downloading Qwen3-4B (Q4_K_M GGUF, ~2.5 GB)..."
  curl -L -C - --progress-bar -o "$GGUF_MODEL" \
    "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf"
fi
ok "$GGUF_MODEL"

echo "== Metal probe =="
clang++ -dynamiclib -std=c++17 -ObjC++ -fno-objc-arc -O1 tools/mtl_spy.mm \
  -framework Metal -framework Foundation -o tools/mtl_spy.dylib
ok "tools/mtl_spy.dylib built"

echo
ok "Setup complete. Next:  ./check.sh        (full, ~10 min)"
echo "                       ./check.sh --quick     (smoke, ~3 min)"
echo "                       ./check.sh --diagnose  (adds a Metal-level trace)"
