"""从本地 Minari Atari expert-v0 数据构造原版 DT 训练数组。"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np


DATASET_IDS = {
    "Breakout": "atari/breakout/expert-v0",
    "Qbert": "atari/qbert/expert-v0",
    "Pong": "atari/pong/expert-v0",
    "Seaquest": "atari/seaquest/expert-v0",
}


def _canonical_game(game: str) -> str:
    for known in DATASET_IDS:
        if known.lower() == game.lower():
            return known
    raise ValueError(f"未知 Atari 游戏: {game}. 可选: {sorted(DATASET_IDS)}")


def _set_minari_paths(data_dir_prefix: str) -> Path:
    data_root = Path(data_dir_prefix).expanduser().resolve()
    os.environ["MINARI_REMOTE"] = "hf://farama-minari"
    os.environ["MINARI_DATASETS_PATH"] = str(data_root)
    return data_root


def _gray84(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 3 and frame.shape[-1] == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    elif frame.ndim != 2:
        raise ValueError(f"不支持的 observation 形状: {frame.shape}")
    return cv2.resize(frame, (84, 84), interpolation=cv2.INTER_AREA).astype(np.uint8)


def _stack_frames(frames: np.ndarray, timestep: int) -> np.ndarray:
    stacked = np.zeros((4, 84, 84), dtype=np.uint8)
    for offset in range(4):
        source = timestep - (3 - offset)
        if source >= 0:
            stacked[offset] = frames[source]
    return stacked


def _discount_cumsum(rewards: np.ndarray) -> np.ndarray:
    return np.cumsum(rewards[::-1], dtype=np.float32)[::-1].copy()


def create_dataset(
    num_buffers,
    num_steps,
    game,
    data_dir_prefix,
    trajectories_per_buffer,
):
    """返回与原版 create_dataset 相同格式的数据。

    num_buffers 和 trajectories_per_buffer 是原版 DQN replay 参数。Minari 数据不需要
    这两个参数，这里保留形参只是为了兼容原版 run_dt_atari.py 的调用方式。
    """

    del num_buffers, trajectories_per_buffer
    canonical_game = _canonical_game(game)
    data_root = _set_minari_paths(data_dir_prefix)

    import minari

    dataset = minari.load_dataset(DATASET_IDS[canonical_game], download=False)
    obss: list[np.ndarray] = []
    actions: list[int] = []
    returns: list[float] = []
    done_idxs: list[int] = []
    stepwise_returns: list[float] = []
    timestep_chunks: list[np.ndarray] = []

    for episode_id, episode in enumerate(dataset):
        episode_actions = np.asarray(episode.actions, dtype=np.int64).reshape(-1)
        episode_rewards = np.asarray(episode.rewards, dtype=np.float32).reshape(-1)
        raw_observations = episode.observations[:-1]
        if len(raw_observations) != len(episode_actions):
            raise ValueError(
                f"{canonical_game} episode {episode_id} observation/action 长度不一致"
            )

        frames = np.asarray([_gray84(np.asarray(frame)) for frame in raw_observations])
        for timestep in range(len(episode_actions)):
            obss.append(_stack_frames(frames, timestep))
        actions.extend(int(action) for action in episode_actions)
        stepwise_returns.extend(float(reward) for reward in episode_rewards)
        returns.append(float(episode_rewards.sum()))
        done_idxs.append(len(obss))
        timestep_chunks.append(np.arange(len(episode_actions), dtype=np.int64))

        if num_steps > 0 and len(obss) >= num_steps:
            break

    if not obss:
        raise RuntimeError(f"没有从 {data_root} 读取到 {canonical_game} 数据")

    actions_array = np.asarray(actions, dtype=np.int64)
    stepwise_returns_array = np.asarray(stepwise_returns, dtype=np.float32)
    done_idxs_array = np.asarray(done_idxs, dtype=np.int64)
    returns_array = np.asarray(returns, dtype=np.float32)

    rtg_chunks = []
    start = 0
    for end in done_idxs:
        rtg_chunks.append(_discount_cumsum(stepwise_returns_array[start:end]))
        start = end
    rtgs = np.concatenate(rtg_chunks).astype(np.float32)
    timesteps = np.concatenate(timestep_chunks).astype(np.int64)

    print(
        f"loaded {canonical_game} Minari expert-v0 from {data_root}: "
        f"{len(done_idxs)} episodes, {len(obss)} transitions"
    )
    print("returns:", returns_array.tolist())
    print("max rtg is %d" % max(rtgs))
    print("max timestep is %d" % max(timesteps))

    return obss, actions_array, returns_array, done_idxs_array, rtgs, timesteps
