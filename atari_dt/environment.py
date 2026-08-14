"""两套模型共用的 Gymnasium ALE 评估环境。"""

from __future__ import annotations

from collections import deque
from functools import partial
from typing import Any

import gymnasium as gym
import numpy as np

from atari_dt.data import preprocess_frame
from atari_dt.config import (
    FRAME_HEIGHT,
    FRAME_SKIP,
    FRAME_STACK,
    FRAME_WIDTH,
    MAX_EPISODE_STEPS,
    NOOP_MAX,
    STICKY_ACTION_PROBABILITY,
    GameConfig,
)


class AtariEvaluationWrapper(gym.Wrapper):
    """统一 no-op、灰度缩放和四帧堆叠，不使用 life-loss terminal。"""

    def __init__(self, env: gym.Env, noop_max: int = NOOP_MAX):
        super().__init__(env)
        self.noop_max = noop_max
        self._frames: deque[np.ndarray] = deque(maxlen=FRAME_STACK)
        self.observation_space = gym.spaces.Box(
            low=0,
            high=255,
            shape=(FRAME_STACK, FRAME_HEIGHT, FRAME_WIDTH),
            dtype=np.uint8,
        )

    def _reset_stack(self, observation: np.ndarray) -> np.ndarray:
        """用三个零帧和当前帧初始化 context。"""

        self._frames.clear()
        for _ in range(FRAME_STACK - 1):
            self._frames.append(
                np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8)
            )
        self._frames.append(preprocess_frame(observation))
        return np.stack(self._frames, axis=0)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        # 1. reset(seed) 同时固定 ALE 和 no-op 数量的随机源。
        observation, info = self.env.reset(seed=seed, options=options)
        noops = int(self.env.unwrapped.np_random.integers(1, self.noop_max + 1))

        # 2. no-op 只负责构造固定初始条件，不计入模型动作或 Episode Return。
        for _ in range(noops):
            observation, _, terminated, truncated, step_info = self.env.step(0)
            info.update(step_info)
            if terminated or truncated:
                observation, info = self.env.reset()

        # 3. 每局都从零填充的四帧状态开始，与离线数据预处理一致。
        info["evaluation_noops"] = noops
        return self._reset_stack(np.asarray(observation)), info

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        observation, reward, terminated, truncated, info = self.env.step(int(action))
        self._frames.append(preprocess_frame(np.asarray(observation)))
        return (
            np.stack(self._frames, axis=0),
            float(reward),
            bool(terminated),
            bool(truncated),
            info,
        )


def make_atari_evaluation_env(env_id: str) -> gym.Env:
    """创建单个固定参数的 ALE 环境。"""

    # 1. Gymnasium 1.x 需要显式注册 ale_py 环境。
    import ale_py

    gym.register_envs(ale_py)

    # 2. ALE 自身执行四帧 action repeat，禁用 sticky action 和完整动作空间。
    env = gym.make(
        env_id,
        obs_type="rgb",
        frameskip=FRAME_SKIP,
        repeat_action_probability=STICKY_ACTION_PROBABILITY,
        full_action_space=False,
        max_num_frames_per_episode=FRAME_SKIP * MAX_EPISODE_STEPS,
    )

    # 3. wrapper 不引入 life-loss termination，也不会自动执行 FIRE 动作。
    return AtariEvaluationWrapper(env)


def make_vector_evaluation_env(config: GameConfig, count: int) -> gym.vector.VectorEnv:
    """用独立进程并行推进固定数量的 ALE episode。"""

    env_fns = [partial(make_atari_evaluation_env, config.env_id) for _ in range(count)]
    return gym.vector.AsyncVectorEnv(env_fns, shared_memory=True)
