#!/bin/bash
set -ex  # 途中で失敗したら終了

# ===== モデル一覧 =====
MODELS=(
  "meta-llama/Llama-3.2-3B-Instruct"
  "Qwen/Qwen2.5-3B-Instruct"
  "Qwen/Qwen3-4B"
  "Qwen/Qwen3-1.7B"
  "Qwen/Qwen3-4B-Instruct-2507"
)

# ===== 実行ループ =====
for MODEL in "${MODELS[@]}"; do
  echo "=== Running $MODEL ==="
  uv run translate_wmt23.py --model "$MODEL"
done

