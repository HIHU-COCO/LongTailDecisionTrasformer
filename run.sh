#!/usr/bin/env bash
set -euo pipefail

# 1. 默认执行完整协议；路径可通过环境变量覆盖，便于在不同机器运行。
stage="${STAGE:-all}"
data_dir="${DATA_DIR:-../../data/atari}"
output_dir="${OUTPUT_DIR:-./my_results}"
arguments=(
    --stage "${stage}"
    --games breakout qbert pong seaquest
    --methods baseline dt_k50 scope game_tars outsample
    --seeds 123
    --epochs 5
    --eval_episodes 10
    --num_workers "${NUM_WORKERS:-4}"
    --data_dir_prefix "${data_dir}"
    --output_dir "${output_dir}"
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
