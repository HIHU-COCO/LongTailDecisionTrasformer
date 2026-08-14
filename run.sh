#!/usr/bin/env bash
set -euo pipefail

# 1. 默认执行完整协议；STAGE 可设为 train、diagnose、rollout、summarize 或 plot。
stage="${STAGE:-all}"
arguments=(
    --stage "${stage}"
    --games breakout qbert pong seaquest
    --methods baseline dt_k50 scope game_tars outsample
    --seeds 123
    --epochs 5
    --eval_episodes 10
    --num_workers "${NUM_WORKERS:-4}"
    --data_dir_prefix ../../data/atari
    --output_dir ./my_results
)

# 2. 协议变化会自动清旧结果；CLEAN_RESULTS=1 可手动从头重跑同一协议。
if [[ "${CLEAN_RESULTS:-0}" == "1" ]]; then
    arguments+=(--clean_results)
fi

# 3. FORCE=1 用于重新计算所选阶段，默认跳过完整产物。
if [[ "${FORCE:-0}" == "1" ]]; then
    arguments+=(--force)
fi

python run_my_dt_atari.py "${arguments[@]}"
