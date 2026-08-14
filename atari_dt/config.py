"""Atari 动作分布实验的固定配置。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GameConfig:
    """单个 Atari 游戏的固定实验参数。"""

    name: str
    dataset_id: str
    env_id: str
    action_size: int
    context_size: int
    target_return: float
    batch_size: int


# 1. 所有游戏严格使用用户确认的上下文长度和目标回报。
GAME_CONFIGS = {
    "breakout": GameConfig(
        name="breakout",
        dataset_id="atari/breakout/expert-v0",
        env_id="ALE/Breakout-v5",
        action_size=4,
        context_size=30,
        target_return=90.0,
        batch_size=128,
    ),
    "qbert": GameConfig(
        name="qbert",
        dataset_id="atari/qbert/expert-v0",
        env_id="ALE/Qbert-v5",
        action_size=6,
        context_size=30,
        target_return=14000.0,
        batch_size=128,
    ),
    "pong": GameConfig(
        name="pong",
        dataset_id="atari/pong/expert-v0",
        env_id="ALE/Pong-v5",
        action_size=6,
        context_size=50,
        target_return=20.0,
        batch_size=512,
    ),
    "seaquest": GameConfig(
        name="seaquest",
        dataset_id="atari/seaquest/expert-v0",
        env_id="ALE/Seaquest-v5",
        action_size=18,
        context_size=30,
        target_return=1150.0,
        batch_size=128,
    ),
}

# 2. 五个 epoch 恰好对应五次 20% 进度推进。
TRAINING_EPOCHS = 5
CHECKPOINT_PROGRESS = (0, 20, 40, 60, 80, 100)
ONLINE_EVALUATION_PROGRESS = (100,)
EVALUATION_SEEDS = tuple(range(1000, 1010))
EVALUATION_EPISODES = len(EVALUATION_SEEDS)

# 3. 两套模型共同使用的网络和优化器参数。
NUM_LAYERS = 6
NUM_HEADS = 8
EMBEDDING_SIZE = 128
LEARNING_RATE = 6e-4
WEIGHT_DECAY = 0.1
BETAS = (0.9, 0.95)
GRAD_NORM_CLIP = 1.0
WARMUP_TOKENS = 512 * 20
MODEL_SEED = 123

# 4. 环境参数只允许在这里定义，避免训练和评估产生隐式差异。
FRAME_SKIP = 4
FRAME_STACK = 4
FRAME_HEIGHT = 84
FRAME_WIDTH = 84
NOOP_MAX = 30
STICKY_ACTION_PROBABILITY = 0.0
MAX_EPISODE_STEPS = 27000

# 5. 所有新增实验产物都使用 my_ 前缀。
MY_ATARI_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = MY_ATARI_ROOT.parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "atari"
RESULT_ROOT = PROJECT_ROOT / "my_results"
CHECKPOINT_ROOT = RESULT_ROOT / "my_checkpoints"
FIGURE_ROOT = RESULT_ROOT / "my_figures"
LOG_ROOT = RESULT_ROOT / "my_logs"

MODEL_NAMES = ("dt", "d3rlpy_dt")


def ensure_result_directories() -> None:
    """创建统一的实验输出目录。"""

    for path in (RESULT_ROOT, CHECKPOINT_ROOT, FIGURE_ROOT, LOG_ROOT):
        path.mkdir(parents=True, exist_ok=True)


def checkpoint_path(game: str, model: str, progress: int) -> Path:
    """返回带有明确模型、游戏和训练进度的检查点路径。"""

    suffix = ".d3" if model == "d3rlpy_dt" else ".pt"
    return CHECKPOINT_ROOT / f"my_{game}_{model}_{progress:03d}pct{suffix}"
