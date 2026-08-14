"""Minari Atari 数据读取、预处理和序列采样。"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from atari_dt.config import (
    DATA_ROOT,
    FRAME_HEIGHT,
    FRAME_STACK,
    FRAME_WIDTH,
    GameConfig,
    RESULT_ROOT,
)


@dataclass(frozen=True)
class AtariEpisode:
    """预处理后的完整 Atari episode。"""

    frames: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    returns_to_go: np.ndarray
    terminated: bool

    @property
    def length(self) -> int:
        return int(self.actions.shape[0])


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """把原始 RGB Atari 画面转成单通道 84x84 uint8。"""

    # 1. ALE 返回 RGB，先按统一公式转换为灰度。
    if frame.ndim == 3 and frame.shape[-1] == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    elif frame.ndim == 2:
        gray = frame
    else:
        raise ValueError(f"不支持的 Atari 画面形状: {frame.shape}")

    # 2. 训练数据和 Rollout 都使用相同的 AREA 缩放。
    resized = cv2.resize(
        gray,
        (FRAME_WIDTH, FRAME_HEIGHT),
        interpolation=cv2.INTER_AREA,
    )
    return np.asarray(resized, dtype=np.uint8)


def _discount_cumsum(rewards: np.ndarray) -> np.ndarray:
    """计算未折扣的 return-to-go。"""

    return np.cumsum(rewards[::-1], dtype=np.float32)[::-1].copy()


def _set_minari_paths(data_root: Path) -> None:
    """让 Minari 只读取当前仓库中的离线数据。"""

    os.environ["MINARI_REMOTE"] = "hf://farama-minari"
    os.environ["MINARI_DATASETS_PATH"] = str(data_root.resolve())


def load_atari_episodes(config: GameConfig) -> list[AtariEpisode]:
    """完整读取一个 expert-v0 数据集，不做任何数据划分。"""

    # 1. 严格关闭下载，保证实验使用仓库中固定的数据版本。
    _set_minari_paths(DATA_ROOT)
    import minari

    dataset = minari.load_dataset(config.dataset_id, download=False)
    episodes: list[AtariEpisode] = []

    # 2. 每个 transition 使用对应的 s_t，最后一个 s_{t+1} 不参与动作训练。
    for episode_id, episode in enumerate(dataset):
        actions = np.asarray(episode.actions, dtype=np.int64).reshape(-1)
        rewards = np.asarray(episode.rewards, dtype=np.float32).reshape(-1)
        raw_observations = episode.observations[:-1]
        if len(raw_observations) != len(actions) or len(actions) != len(rewards):
            raise ValueError(
                f"{config.name} episode {episode_id} 的状态、动作、奖励长度不一致"
            )

        frames = np.empty(
            (len(actions), 1, FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8
        )
        for index, frame in enumerate(raw_observations):
            frames[index, 0] = preprocess_frame(np.asarray(frame))

        terminations = np.asarray(episode.terminations, dtype=bool).reshape(-1)
        terminated = bool(terminations[-1]) if len(terminations) else True
        episodes.append(
            AtariEpisode(
                frames=frames,
                actions=actions,
                rewards=rewards,
                returns_to_go=_discount_cumsum(rewards),
                terminated=terminated,
            )
        )

    # 3. 加载后立即核对动作范围，防止环境动作空间和数据集错位。
    all_actions = np.concatenate([episode.actions for episode in episodes])
    if all_actions.size == 0:
        raise ValueError(f"{config.name} 数据集没有有效 transition")
    if int(all_actions.min()) < 0 or int(all_actions.max()) >= config.action_size:
        raise ValueError(
            f"{config.name} 动作范围 {all_actions.min()}..{all_actions.max()} "
            f"超出 0..{config.action_size - 1}"
        )
    return episodes


def stack_episode_frames(frames: np.ndarray, timesteps: np.ndarray) -> np.ndarray:
    """按 episode 边界构造四帧状态，边界之前统一补零。"""

    # 1. 生成每个目标时刻对应的四个历史帧下标。
    offsets = np.arange(-(FRAME_STACK - 1), 1, dtype=np.int64)
    frame_indices = timesteps[:, None] + offsets[None, :]
    valid = frame_indices >= 0

    # 2. 先裁剪下标完成向量化读取，再清空 episode 之前的无效帧。
    clipped = np.clip(frame_indices, 0, len(frames) - 1)
    stacked = frames[clipped, 0].copy()
    stacked[~valid] = 0
    return stacked


class AtariSequenceDataset(Dataset):
    """为两套 Decision Transformer 提供完全相同的完整上下文序列。"""

    def __init__(self, episodes: list[AtariEpisode], context_size: int):
        self.episodes = episodes
        self.context_size = context_size

        # 1. 只选择能形成完整 context 的终点，避免把 padding action 纳入损失。
        episode_ids: list[np.ndarray] = []
        end_indices: list[np.ndarray] = []
        for episode_id, episode in enumerate(episodes):
            if episode.length < context_size:
                raise ValueError(
                    f"episode {episode_id} 长度 {episode.length} 小于 context {context_size}"
                )
            ends = np.arange(context_size - 1, episode.length, dtype=np.int64)
            episode_ids.append(np.full_like(ends, episode_id))
            end_indices.append(ends)
        self._episode_ids = np.concatenate(episode_ids)
        self._end_indices = np.concatenate(end_indices)

    def __len__(self) -> int:
        return int(self._end_indices.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        episode_id = int(self._episode_ids[index])
        end = int(self._end_indices[index]) + 1
        start = end - self.context_size
        episode = self.episodes[episode_id]
        timesteps = np.arange(start, end, dtype=np.int64)

        # 2. 状态保持 uint8 到 pinned memory，传入 GPU 后再归一化。
        states = stack_episode_frames(episode.frames, timesteps)
        actions = episode.actions[start:end, None]
        rewards = episode.rewards[start:end, None]
        returns_to_go = episode.returns_to_go[start:end, None]

        # 3. d3rlpy 的训练时间步从 1 开始；原版 DT 另存 context 起点。
        d3rlpy_timesteps = timesteps + 1
        dt_start_timestep = np.asarray([[start]], dtype=np.int64)
        return (
            torch.from_numpy(states),
            torch.from_numpy(actions),
            torch.from_numpy(rewards),
            torch.from_numpy(returns_to_go),
            torch.from_numpy(d3rlpy_timesteps),
            torch.from_numpy(dt_start_timestep),
        )


def dataset_action_rows(
    game: str, episodes: Iterable[AtariEpisode], action_size: int
) -> list[dict[str, int | float | str]]:
    """统计包含零频动作在内的完整数据动作分布。"""

    actions = np.concatenate([episode.actions for episode in episodes])
    counts = np.bincount(actions, minlength=action_size)[:action_size]
    total = int(counts.sum())
    return [
        {
            "game": game,
            "action_id": action_id,
            "count": int(count),
            "percentage": float(count * 100.0 / total),
        }
        for action_id, count in enumerate(counts)
    ]


def save_dataset_action_rows(
    game: str, rows: list[dict[str, int | float | str]]
) -> Path:
    """保存单游戏原始动作统计，供后续独立重画图。"""

    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    path = RESULT_ROOT / f"my_{game}_dataset_action_distribution.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=("game", "action_id", "count", "percentage")
        )
        writer.writeheader()
        writer.writerows(rows)
    return path
