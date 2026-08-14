"""在 Minari Atari expert-v0 上运行五种 Decision Transformer 实验。"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import math
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

from create_minari_dataset import create_dataset
from mingpt.model_atari import GPT, GPTConfig
from mingpt.utils import set_seed


SCRIPT_ROOT = Path(__file__).resolve().parent
CHECKPOINT_PROGRESS = (0, 20, 40, 60, 80, 100)
TRAINING_SEEDS = (123,)
EVALUATION_SEEDS = tuple(range(1000, 1010))
OFFLINE_PREDICTION_REPEATS = 3
METHOD_ORDER = ("baseline", "dt_k50", "scope", "game_tars", "outsample")
TRAINING_METHODS = ("baseline", "dt_k50", "scope", "game_tars")


@dataclass(frozen=True)
class GameSpec:
    name: str
    env_id: str
    action_size: int
    target_return: float
    batch_size: int


@dataclass(frozen=True)
class MethodSpec:
    name: str
    label: str
    context_length: int
    sampler: str
    loss: str
    action_selection: str
    checkpoint_source: str


GAME_SPECS = {
    "breakout": GameSpec("Breakout", "ALE/Breakout-v5", 4, 90.0, 128),
    "qbert": GameSpec("Qbert", "ALE/Qbert-v5", 6, 14000.0, 128),
    "pong": GameSpec("Pong", "ALE/Pong-v5", 6, 20.0, 512),
    "seaquest": GameSpec("Seaquest", "ALE/Seaquest-v5", 18, 1150.0, 128),
}

METHOD_SPECS = {
    # 1. 除 DT K=50 外统一使用 K=10，OutSample 复用 Baseline 权重。
    "baseline": MethodSpec(
        "baseline",
        "Baseline (K=10)",
        10,
        "uniform",
        "cross_entropy",
        "argmax",
        "baseline",
    ),
    "dt_k50": MethodSpec(
        "dt_k50", "DT K=50", 50, "uniform", "cross_entropy", "argmax", "dt_k50"
    ),
    "scope": MethodSpec(
        "scope", "SCOPE (K=10)", 10, "scope_top15_x3", "cross_entropy", "argmax", "scope"
    ),
    "game_tars": MethodSpec(
        "game_tars",
        "Game-TARS (K=10)",
        10,
        "uniform",
        "repeat_weighted_cross_entropy",
        "argmax",
        "game_tars",
    ),
    "outsample": MethodSpec(
        "outsample",
        "OutSample (K=10)",
        10,
        "uniform",
        "cross_entropy",
        "multinomial",
        "baseline",
    ),
}

METHOD_COLORS = {
    "baseline": "#4e79a7",
    "dt_k50": "#f28e2b",
    "scope": "#59a14f",
    "game_tars": "#7b4fa3",
    "outsample": "#8c564b",
}
METHOD_MARKERS = {
    "baseline": "o",
    "dt_k50": "s",
    "scope": "D",
    "game_tars": "^",
    "outsample": "*",
}


def canonical_game(game: str) -> str:
    key = game.lower()
    if key not in GAME_SPECS:
        raise ValueError(f"未知 Atari 游戏: {game}. 可选: {sorted(GAME_SPECS)}")
    return key


def episode_bounds(done_idxs: np.ndarray) -> list[tuple[int, int]]:
    """把累计终点转换为不跨 episode 的半开区间。"""

    starts = np.concatenate((np.asarray([0], dtype=np.int64), done_idxs[:-1]))
    return [(int(start), int(end)) for start, end in zip(starts, done_idxs)]


def repeat_token_weights(actions: np.ndarray, done_idxs: np.ndarray) -> np.ndarray:
    """按完整 episode 计算 0.5^(k_t-1) 重复动作权重。"""

    weights = np.ones(len(actions), dtype=np.float32)
    for start, end in episode_bounds(done_idxs):
        repeat_length = 1
        for index in range(start + 1, end):
            if actions[index] == actions[index - 1]:
                repeat_length += 1
            else:
                repeat_length = 1
            weights[index] = math.pow(0.5, repeat_length - 1)
    return weights


class TrainingWindowDataset(Dataset):
    """只生成 episode 内完整窗口，并附带 Game-TARS token 权重。"""

    def __init__(
        self,
        observations: Sequence[np.ndarray],
        actions: np.ndarray,
        done_idxs: np.ndarray,
        rtgs: np.ndarray,
        timesteps: np.ndarray,
        context_length: int,
    ) -> None:
        self.observations = observations
        self.actions = actions
        self.rtgs = rtgs
        self.timesteps = timesteps
        self.context_length = context_length
        self.done_idxs = done_idxs
        self.repeat_weights = repeat_token_weights(actions, done_idxs)

        # 1. 每个起点都能在同一 episode 内形成完整 K 长度窗口。
        starts: list[np.ndarray] = []
        for episode_start, episode_end in episode_bounds(done_idxs):
            last_start = episode_end - context_length
            if last_start < episode_start:
                raise ValueError(
                    f"episode 长度 {episode_end - episode_start} 小于 K={context_length}"
                )
            starts.append(
                np.arange(episode_start, last_start + 1, dtype=np.int64)
            )
        self.starts = np.concatenate(starts)

    def __len__(self) -> int:
        return int(len(self.starts))

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        start = int(self.starts[index])
        end = start + self.context_length
        states = torch.from_numpy(np.asarray(self.observations[start:end]))
        actions = torch.from_numpy(self.actions[start:end, None])
        rtgs = torch.from_numpy(self.rtgs[start:end, None])
        timestep = torch.tensor([[int(self.timesteps[start])]], dtype=torch.int64)
        weights = torch.from_numpy(self.repeat_weights[start:end, None])
        return states, actions, rtgs, timestep, weights

    def scope_sampling_weights(self) -> np.ndarray:
        """将动作熵最高 15% 窗口的采样权重设为 3。"""

        entropies = np.empty(len(self), dtype=np.float64)
        for row, start_value in enumerate(self.starts):
            start = int(start_value)
            window_actions = self.actions[start : start + self.context_length]
            counts = np.bincount(window_actions)
            probabilities = counts[counts > 0].astype(np.float64) / len(window_actions)
            entropies[row] = -float(np.sum(probabilities * np.log(probabilities)))

        # 2. 并列时按窗口索引稳定打破，确保恰好选中 ceil(15%)。
        selected_count = max(1, math.ceil(len(self) * 0.15))
        order = np.lexsort((np.arange(len(self), dtype=np.int64), entropies))
        weights = np.ones(len(self), dtype=np.float64)
        weights[order[-selected_count:]] = 3.0
        return weights


class FixedLengthEndpointDataset(Dataset):
    """提供同一历史长度的离线 endpoint，覆盖每个真实 transition。"""

    def __init__(
        self,
        observations: Sequence[np.ndarray],
        actions: np.ndarray,
        rtgs: np.ndarray,
        timesteps: np.ndarray,
        endpoints: np.ndarray,
        history_length: int,
    ) -> None:
        self.observations = observations
        self.actions = actions
        self.rtgs = rtgs
        self.timesteps = timesteps
        self.endpoints = endpoints
        self.history_length = history_length

    def __len__(self) -> int:
        return int(len(self.endpoints))

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        endpoint = int(self.endpoints[index])
        start = endpoint - self.history_length + 1
        states = torch.from_numpy(np.asarray(self.observations[start : endpoint + 1]))
        previous_actions = torch.from_numpy(self.actions[start:endpoint, None])
        rtgs = torch.from_numpy(self.rtgs[start : endpoint + 1, None])
        timestep = torch.tensor([[int(self.timesteps[start])]], dtype=torch.int64)
        target = torch.tensor(int(self.actions[endpoint]), dtype=torch.int64)
        return states, previous_actions, rtgs, timestep, target


@dataclass
class ExperimentData:
    observations: Sequence[np.ndarray]
    actions: np.ndarray
    returns: np.ndarray
    done_idxs: np.ndarray
    rtgs: np.ndarray
    timesteps: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="运行 Atari Baseline K=10、DT K=50、SCOPE、Game-TARS 和 OutSample 实验"
    )
    parser.add_argument(
        "--games", nargs="+", choices=tuple(GAME_SPECS), default=list(GAME_SPECS)
    )
    parser.add_argument(
        "--methods", nargs="+", choices=METHOD_ORDER, default=list(METHOD_ORDER)
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(TRAINING_SEEDS))
    parser.add_argument(
        "--stage",
        choices=("manifest", "train", "diagnose", "rollout", "summarize", "plot", "all"),
        default="all",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--num_steps", type=int, default=0)
    parser.add_argument("--num_buffers", type=int, default=50)
    parser.add_argument("--trajectories_per_buffer", type=int, default=10)
    parser.add_argument("--data_dir_prefix", type=str, default="../../data/atari")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--output_dir", type=str, default="./my_results")
    parser.add_argument("--eval_episodes", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--clean_results", action="store_true")
    return parser.parse_args()


def resolve_path(path_value: str) -> Path:
    path = Path(path_value).expanduser()
    return path if path.is_absolute() else SCRIPT_ROOT / path


def result_directories(output_dir: Path) -> dict[str, Path]:
    return {
        "checkpoints": output_dir / "checkpoints",
        "logs": output_dir / "logs",
        "records": output_dir / "records",
        "offline_repeats": output_dir / "offline_repeats",
        "rollouts": output_dir / "rollouts",
        "summaries": output_dir / "summaries",
        "figures": output_dir / "figures",
    }


def ensure_result_directories(output_dir: Path) -> dict[str, Path]:
    directories = result_directories(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in directories.values():
        path.mkdir(parents=True, exist_ok=True)
    return directories


def clean_generated_results(output_dir: Path) -> None:
    """只清理本实验生成目录和旧汇总图，保留 data_inspection。"""

    # 1. 定向删除可重建产物，避免旧协议文件参与新汇总。
    for path in result_directories(output_dir).values():
        if path.exists():
            shutil.rmtree(path)
    for path in output_dir.glob("my_*"):
        if path.is_file() and path.suffix in {".pt", ".csv", ".json", ".jsonl"}:
            path.unlink()
    for filename in (
        "Pexpert_Action.png",
        "Pexpert_Ppred_Proll_Action.png",
        "Loss.png",
        "HeadPrecision_TailPrecision.png",
        "HeadPercision_TailPercisionl.png",
        "HeadRecall_TailRecall.png",
        "HeadF1_TailF1.png",
        "HeadF1_TailF1-checkpoint.png",
        "HeadPrecision.png",
        "TailPrecision.png",
        "HeadRecall.png",
        "TailRecall.png",
        "HeadF1.png",
        "TailF1.png",
        "OnlineScore.csv",
        "OnlineScore.png",
        "record_csv.png",
    ):
        path = output_dir / filename
        if path.exists():
            path.unlink()


def artifact_prefix(game: str, method: str, seed: int, progress: int | None = None) -> str:
    prefix = f"my_{game}_{method}_seed{seed:03d}"
    return prefix if progress is None else f"{prefix}_{progress:03d}pct"


def checkpoint_path(
    output_dir: Path, game: str, method: str, seed: int, progress: int
) -> Path:
    source = METHOD_SPECS[method].checkpoint_source
    return (
        result_directories(output_dir)["checkpoints"]
        / f"{artifact_prefix(game, source, seed, progress)}.pt"
    )


def record_path(
    output_dir: Path, game: str, method: str, seed: int, progress: int
) -> Path:
    return (
        result_directories(output_dir)["records"]
        / f"{artifact_prefix(game, method, seed, progress)}_record.csv"
    )


def group_metric_path(
    output_dir: Path, game: str, method: str, seed: int, progress: int
) -> Path:
    return (
        result_directories(output_dir)["records"]
        / f"{artifact_prefix(game, method, seed, progress)}_head_tail.csv"
    )


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"不能写入空 CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def load_game_data(args: argparse.Namespace, game: str) -> ExperimentData:
    spec = GAME_SPECS[game]
    arrays = create_dataset(
        args.num_buffers,
        args.num_steps,
        spec.name,
        str(resolve_path(args.data_dir_prefix)),
        args.trajectories_per_buffer,
    )
    data = ExperimentData(*arrays)
    if len(data.done_idxs) != 10 and args.num_steps == 0:
        raise RuntimeError(f"{game} 应加载 10 条 expert trajectory，实际为 {len(data.done_idxs)}")
    if int(data.actions.min()) < 0 or int(data.actions.max()) >= spec.action_size:
        raise ValueError(f"{game} 离线动作超出 0..{spec.action_size - 1}")
    return data


def build_model(game: str, method: str, data: ExperimentData, device: torch.device) -> GPT:
    game_spec = GAME_SPECS[game]
    method_spec = METHOD_SPECS[method]
    config = GPTConfig(
        game_spec.action_size,
        method_spec.context_length * 3,
        n_layer=6,
        n_head=8,
        n_embd=128,
        model_type="reward_conditioned",
        max_timestep=int(data.timesteps.max()),
    )
    return GPT(config).to(device)


def configure_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("正式 Atari 实验要求 CUDA")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    return torch.device("cuda:0")


def make_training_loader(
    dataset: TrainingWindowDataset,
    method: MethodSpec,
    batch_size: int,
    workers: int,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    kwargs: dict[str, object] = {
        "dataset": dataset,
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": True,
        "drop_last": False,
        "persistent_workers": workers > 0,
        "generator": generator,
    }
    if workers > 0:
        kwargs["prefetch_factor"] = 2

    # 1. SCOPE 只替换 sampler，模型、batch 数和优化器保持不变。
    if method.sampler == "scope_top15_x3":
        sampler = WeightedRandomSampler(
            torch.from_numpy(dataset.scope_sampling_weights()).double(),
            num_samples=len(dataset),
            replacement=True,
            generator=generator,
        )
        kwargs["sampler"] = sampler
    else:
        kwargs["shuffle"] = True
    return DataLoader(**kwargs)


def learning_rate_at(
    processed_tokens: int, final_tokens: int, base_learning_rate: float
) -> float:
    warmup_tokens = 512 * 20
    if processed_tokens < warmup_tokens:
        multiplier = processed_tokens / max(1, warmup_tokens)
    else:
        progress = (processed_tokens - warmup_tokens) / max(
            1, final_tokens - warmup_tokens
        )
        multiplier = max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return float(base_learning_rate * multiplier)


def save_checkpoint(
    path: Path,
    model: GPT,
    game: str,
    method: str,
    seed: int,
    epoch: int,
    progress: int,
    optimizer_updates: int,
    processed_tokens: int,
) -> None:
    """中间 checkpoint 只保存评估所需权重，减少磁盘占用。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "game": game,
            "method": method,
            "method_spec": asdict(METHOD_SPECS[method]),
            "training_seed": seed,
            "epoch": epoch,
            "checkpoint_percentage": progress,
            "optimizer_updates": optimizer_updates,
            "processed_tokens": processed_tokens,
        },
        path,
    )


def load_checkpoint_model(
    output_dir: Path,
    game: str,
    method: str,
    seed: int,
    progress: int,
    data: ExperimentData,
    device: torch.device,
) -> GPT:
    source = METHOD_SPECS[method].checkpoint_source
    path = checkpoint_path(output_dir, game, method, seed, progress)
    if not path.exists():
        raise FileNotFoundError(f"缺少 checkpoint: {path}")
    model = build_model(game, source, data, device)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    expected_spec = asdict(METHOD_SPECS[source])
    if checkpoint.get("method_spec") != expected_spec:
        raise RuntimeError(f"checkpoint 协议与当前配置不一致: {path}")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def tail_action_ids(actions: np.ndarray, action_size: int) -> tuple[int, ...]:
    """将完整离线数据中频率最低一半的动作固定为 Tail。"""

    counts = np.bincount(actions, minlength=action_size)[:action_size]
    order = np.lexsort((np.arange(action_size, dtype=np.int64), counts))
    return tuple(int(action) for action in order[: action_size // 2])


def endpoint_groups(data: ExperimentData, context_length: int) -> dict[int, np.ndarray]:
    """按实际历史长度分组，确保轨迹开头也只评估一次。"""

    groups: dict[int, list[int]] = {length: [] for length in range(1, context_length + 1)}
    for start, end in episode_bounds(data.done_idxs):
        for endpoint in range(start, end):
            length = min(endpoint - start + 1, context_length)
            groups[length].append(endpoint)
    return {
        length: np.asarray(endpoints, dtype=np.int64)
        for length, endpoints in groups.items()
        if endpoints
    }


def stable_sampling_seed(
    game: str, training_seed: int, progress: int, repeat: int, online: bool = False
) -> int:
    game_index = tuple(GAME_SPECS).index(game) + 1
    offset = 500_000 if online else 0
    return offset + game_index * 100_000 + training_seed * 100 + progress + repeat


def prediction_from_logits(
    logits: torch.Tensor,
    mode: str,
    generator: torch.Generator | None,
) -> torch.Tensor:
    if mode == "argmax":
        return torch.argmax(logits, dim=-1)
    probabilities = F.softmax(logits, dim=-1)
    return torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)


def classification_rows(
    confusion_matrices: list[np.ndarray],
    expert_counts: np.ndarray,
    tails: tuple[int, ...],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """从每次采样的混淆矩阵计算逐动作和 Head/Tail 合并指标。"""

    action_size = len(expert_counts)
    total = int(expert_counts.sum())
    tail_set = set(tails)
    descending = np.lexsort(
        (np.arange(action_size, dtype=np.int64), -expert_counts)
    )
    action_rows: list[dict[str, object]] = []

    for rank, action_value in enumerate(descending, start=1):
        action = int(action_value)
        predicted_counts: list[float] = []
        correct_counts: list[float] = []
        precisions: list[float] = []
        recalls: list[float] = []
        f1_values: list[float] = []
        true_count = int(expert_counts[action])
        for confusion in confusion_matrices:
            predicted_count = int(confusion[:, action].sum())
            correct_count = int(confusion[action, action])
            precision = correct_count / predicted_count if predicted_count else 0.0
            recall = correct_count / true_count if true_count else 0.0
            f1 = (
                2.0 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )
            predicted_counts.append(predicted_count)
            correct_counts.append(correct_count)
            precisions.append(precision)
            recalls.append(recall)
            f1_values.append(f1)
        action_rows.append(
            {
                "Action": action,
                "Rank": rank,
                "Group": "Tail" if action in tail_set else "Head",
                "Count": true_count,
                "Pexpert": true_count / total,
                "PredCount": float(np.mean(predicted_counts)),
                "PredCountStd": float(np.std(predicted_counts, ddof=0)),
                "Ppred": float(np.mean(predicted_counts)) / total,
                "PpredStd": float(np.std(predicted_counts, ddof=0)) / total,
                "CorrectCount": float(np.mean(correct_counts)),
                "CorrectCountStd": float(np.std(correct_counts, ddof=0)),
                "Pcorrect": float(np.mean(correct_counts)) / total,
                "Precision": float(np.mean(precisions)),
                "PrecisionStd": float(np.std(precisions, ddof=0)),
                "Recall": float(np.mean(recalls)),
                "RecallStd": float(np.std(recalls, ddof=0)),
                "F1": float(np.mean(f1_values)),
                "F1Std": float(np.std(f1_values, ddof=0)),
            }
        )

    # 1. 组指标先合并各动作 TP/FP/FN，再分别计算每次采样的 P/R/F1。
    group_rows: list[dict[str, object]] = []
    for group, action_ids in (
        ("Head", [action for action in range(action_size) if action not in tail_set]),
        ("Tail", list(tails)),
    ):
        true_count = int(expert_counts[action_ids].sum())
        predicted_counts: list[float] = []
        true_positives: list[float] = []
        false_positives: list[float] = []
        false_negatives: list[float] = []
        precisions: list[float] = []
        recalls: list[float] = []
        f1_values: list[float] = []
        for confusion in confusion_matrices:
            predicted_count = int(confusion[:, action_ids].sum())
            true_positive = int(sum(confusion[action, action] for action in action_ids))
            precision = true_positive / predicted_count if predicted_count else 0.0
            recall = true_positive / true_count if true_count else 0.0
            f1 = (
                2.0 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )
            predicted_counts.append(predicted_count)
            true_positives.append(true_positive)
            false_positives.append(predicted_count - true_positive)
            false_negatives.append(true_count - true_positive)
            precisions.append(precision)
            recalls.append(recall)
            f1_values.append(f1)
        group_rows.append(
            {
                "Group": group,
                "ActionCount": len(action_ids),
                "TrueCount": true_count,
                "Pexpert": true_count / total,
                "PredCount": float(np.mean(predicted_counts)),
                "Ppred": float(np.mean(predicted_counts)) / total,
                "TP": float(np.mean(true_positives)),
                "FP": float(np.mean(false_positives)),
                "FN": float(np.mean(false_negatives)),
                "Precision": float(np.mean(precisions)),
                "PrecisionStd": float(np.std(precisions, ddof=0)),
                "Recall": float(np.mean(recalls)),
                "RecallStd": float(np.std(recalls, ddof=0)),
                "F1": float(np.mean(f1_values)),
                "F1Std": float(np.std(f1_values, ddof=0)),
            }
        )
    return action_rows, group_rows


@torch.inference_mode()
def diagnose_model(
    model: GPT,
    output_dir: Path,
    game: str,
    method: str,
    seed: int,
    progress: int,
    data: ExperimentData,
    workers: int,
    force: bool = False,
) -> Path:
    output_path = record_path(output_dir, game, method, seed, progress)
    head_tail_path = group_metric_path(output_dir, game, method, seed, progress)
    if output_path.exists() and head_tail_path.exists() and not force:
        return output_path

    method_spec = METHOD_SPECS[method]
    game_spec = GAME_SPECS[game]
    # 1. 五种方法的离线 Ppred/F1 均做三次 multinomial 并取均值。
    repeats = OFFLINE_PREDICTION_REPEATS
    confusion_matrices = [
        np.zeros((game_spec.action_size, game_spec.action_size), dtype=np.int64)
        for _ in range(repeats)
    ]
    generators: list[torch.Generator | None] = []
    device = next(model.parameters()).device
    for repeat in range(repeats):
        generator = torch.Generator(device=device)
        generator.manual_seed(stable_sampling_seed(game, seed, progress, repeat))
        generators.append(generator)

    model.eval()
    groups = endpoint_groups(data, method_spec.context_length)
    for history_length, endpoints in groups.items():
        dataset = FixedLengthEndpointDataset(
            data.observations,
            data.actions,
            data.rtgs,
            data.timesteps,
            endpoints,
            history_length,
        )
        # 1. 轨迹开头每种短历史最多十条，避免为小批次反复启动 worker。
        loader_workers = workers if history_length == method_spec.context_length else 0
        loader = DataLoader(
            dataset,
            batch_size=game_spec.batch_size,
            shuffle=False,
            num_workers=loader_workers,
            pin_memory=True,
            persistent_workers=loader_workers > 0,
        )
        progress_bar = tqdm(
            loader,
            desc=f"{game} {method} seed={seed} {progress}% offline L={history_length}",
            dynamic_ncols=True,
        )
        for states, previous_actions, rtgs, timesteps, targets in progress_bar:
            states = states.to(device, non_blocking=True).float().div_(255.0)
            rtgs = rtgs.to(device, non_blocking=True)
            timesteps = timesteps.to(device, non_blocking=True)
            actions_input = (
                None
                if history_length == 1
                else previous_actions.to(device, non_blocking=True)
            )
            logits, _ = model(
                states,
                actions=actions_input,
                targets=None,
                rtgs=rtgs,
                timesteps=timesteps,
            )
            target_values = targets.numpy().astype(np.int64)
            for repeat, generator in enumerate(generators):
                predictions = prediction_from_logits(
                    logits[:, -1], "multinomial", generator
                ).cpu().numpy().astype(np.int64)
                np.add.at(confusion_matrices[repeat], (target_values, predictions), 1)

    expert_counts = np.bincount(
        data.actions, minlength=game_spec.action_size
    )[: game_spec.action_size]
    for confusion in confusion_matrices:
        if not np.array_equal(confusion.sum(axis=1), expert_counts):
            raise RuntimeError(f"{game}/{method} 离线评估未覆盖全部真实动作")
    tails = tail_action_ids(data.actions, game_spec.action_size)
    action_rows, group_rows = classification_rows(
        confusion_matrices, expert_counts, tails
    )

    # 2. record 保存三次采样均值，原始 repeat 混淆统计另存供复核。
    write_csv(output_path, action_rows)
    write_csv(head_tail_path, group_rows)
    repeat_rows: list[dict[str, object]] = []
    for repeat, confusion in enumerate(confusion_matrices):
        for true_action in range(game_spec.action_size):
            for predicted_action in range(game_spec.action_size):
                count = int(confusion[true_action, predicted_action])
                if count:
                    repeat_rows.append(
                        {
                            "game": game,
                            "method": method,
                            "training_seed": seed,
                            "checkpoint_percentage": progress,
                            "repeat": repeat,
                            "true_action": true_action,
                            "predicted_action": predicted_action,
                            "count": count,
                        }
                    )
    repeat_path = (
        result_directories(output_dir)["offline_repeats"]
        / f"{artifact_prefix(game, method, seed, progress)}_confusion.csv"
    )
    write_csv(repeat_path, repeat_rows)
    return output_path


def diagnose_checkpoint(
    output_dir: Path,
    game: str,
    method: str,
    seed: int,
    progress: int,
    data: ExperimentData,
    workers: int,
    device: torch.device,
    force: bool,
) -> Path:
    output_path = record_path(output_dir, game, method, seed, progress)
    head_tail_path = group_metric_path(output_dir, game, method, seed, progress)
    if output_path.exists() and head_tail_path.exists() and not force:
        return output_path
    model = load_checkpoint_model(
        output_dir, game, method, seed, progress, data, device
    )
    try:
        return diagnose_model(
            model,
            output_dir,
            game,
            method,
            seed,
            progress,
            data,
            workers,
            force,
        )
    finally:
        del model
        torch.cuda.empty_cache()


def train_method(
    args: argparse.Namespace,
    output_dir: Path,
    game: str,
    method_name: str,
    seed: int,
    data: ExperimentData,
    logical_methods: set[str],
) -> None:
    method = METHOD_SPECS[method_name]
    game_spec = GAME_SPECS[game]
    paths = [
        checkpoint_path(output_dir, game, method_name, seed, progress)
        for progress in CHECKPOINT_PROGRESS
    ]
    trace_path = (
        result_directories(output_dir)["logs"]
        / f"{artifact_prefix(game, method_name, seed)}_training_steps.csv"
    )
    epoch_path = (
        result_directories(output_dir)["logs"]
        / f"{artifact_prefix(game, method_name, seed)}_training_epochs.csv"
    )
    if (
        all(path.exists() for path in paths)
        and trace_path.exists()
        and epoch_path.exists()
        and not args.force
    ):
        print(f"[skip] {game}/{method_name}/seed={seed} 已训练", flush=True)
        return
    if any(path.exists() for path in paths) and not args.force:
        raise RuntimeError(
            f"检测到不完整结果: {game}/{method_name}/seed={seed}，请加 --force 覆盖"
        )

    set_seed(seed)
    device = configure_device()
    dataset = TrainingWindowDataset(
        data.observations,
        data.actions,
        data.done_idxs,
        data.rtgs,
        data.timesteps,
        method.context_length,
    )
    loader = make_training_loader(
        dataset, method, game_spec.batch_size, args.num_workers, seed
    )
    model = build_model(game, method_name, data, device)
    optimizer = model.configure_optimizers(
        SimpleNamespace(
            weight_decay=0.1,
            learning_rate=6e-4,
            betas=(0.9, 0.95),
        )
    )
    final_tokens = 2 * len(dataset) * method.context_length * 3
    processed_tokens = 0
    optimizer_updates = 0
    trace_rows: list[dict[str, object]] = []
    epoch_rows: list[dict[str, object]] = [
        {
            "game": game,
            "method": method_name,
            "training_seed": seed,
            "epoch": 0,
            "checkpoint_percentage": 0,
            "mean_training_loss": "",
            "learning_rate": 6e-4,
            "optimizer_updates": 0,
        }
    ]

    save_checkpoint(paths[0], model, game, method_name, seed, 0, 0, 0, 0)
    diagnose_model(
        model, output_dir, game, method_name, seed, 0, data, args.num_workers, args.force
    )
    if (
        METHOD_SPECS["outsample"].checkpoint_source == method_name
        and "outsample" in logical_methods
    ):
        diagnose_model(
            model, output_dir, game, "outsample", seed, 0, data, args.num_workers, args.force
        )
    model.train()

    for epoch in range(1, args.epochs + 1):
        losses: list[float] = []
        progress_bar = tqdm(
            loader,
            desc=f"{game} {method_name} seed={seed} epoch {epoch}/{args.epochs}",
            dynamic_ncols=True,
        )
        for batch_index, (states, actions, rtgs, timesteps, weights) in enumerate(
            progress_bar, start=1
        ):
            states = states.to(device, non_blocking=True).float().div_(255.0)
            actions = actions.to(device, non_blocking=True)
            rtgs = rtgs.to(device, non_blocking=True)
            timesteps = timesteps.to(device, non_blocking=True)
            weights = weights.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits, vanilla_loss = model(states, actions, actions, rtgs, timesteps)
            if method.loss == "repeat_weighted_cross_entropy":
                token_losses = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    actions.reshape(-1),
                    reduction="none",
                ).reshape_as(weights)
                # 1. 按公式对加权后的全部有效 token 直接求平均。
                loss = (token_losses * weights).mean()
            else:
                if vanilla_loss is None:
                    raise RuntimeError("原版 DT 未返回训练 loss")
                loss = vanilla_loss

            loss.backward()
            clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer_updates += 1
            processed_tokens += int(actions.numel())
            current_lr = learning_rate_at(processed_tokens, final_tokens, 6e-4)
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = current_lr

            loss_value = float(loss.detach().cpu())
            losses.append(loss_value)
            trace_rows.append(
                {
                    "game": game,
                    "method": method_name,
                    "training_seed": seed,
                    "epoch": epoch,
                    "batch": batch_index,
                    "optimizer_step": optimizer_updates,
                    "loss": loss_value,
                    "learning_rate": current_lr,
                }
            )
            progress_bar.set_postfix(loss=f"{loss_value:.5f}", lr=f"{current_lr:.2e}")

        progress = CHECKPOINT_PROGRESS[epoch]
        epoch_rows.append(
            {
                "game": game,
                "method": method_name,
                "training_seed": seed,
                "epoch": epoch,
                "checkpoint_percentage": progress,
                "mean_training_loss": float(np.mean(losses)),
                "learning_rate": current_lr,
                "optimizer_updates": optimizer_updates,
            }
        )
        write_csv(trace_path, trace_rows)
        write_csv(epoch_path, epoch_rows)
        save_checkpoint(
            paths[epoch],
            model,
            game,
            method_name,
            seed,
            epoch,
            progress,
            optimizer_updates,
            processed_tokens,
        )

        # 2. 每个 checkpoint 保存后立即生成离线 record 表。
        diagnose_model(
            model,
            output_dir,
            game,
            method_name,
            seed,
            progress,
            data,
            args.num_workers,
            args.force,
        )
        if (
            METHOD_SPECS["outsample"].checkpoint_source == method_name
            and "outsample" in logical_methods
        ):
            diagnose_model(
                model,
                output_dir,
                game,
                "outsample",
                seed,
                progress,
                data,
                args.num_workers,
                args.force,
            )
        model.train()

    del model, optimizer, loader, dataset
    torch.cuda.empty_cache()


@torch.inference_mode()
def predict_online_actions(
    model: GPT,
    method: MethodSpec,
    observation_histories: list[list[np.ndarray]],
    action_histories: list[list[int]],
    return_histories: list[list[float]],
    active_indices: np.ndarray,
    timestep: int,
    generator: torch.Generator | None,
) -> np.ndarray:
    length = min(timestep + 1, method.context_length)
    states = np.stack(
        [observation_histories[index][-length:] for index in active_indices]
    )
    rtgs = np.asarray(
        [return_histories[index][-length:] for index in active_indices],
        dtype=np.float32,
    )[..., None]
    start_timestep = min(
        max(0, timestep - length + 1), int(model.config.max_timestep)
    )
    timesteps = np.full(
        (len(active_indices), 1, 1), start_timestep, dtype=np.int64
    )
    device = next(model.parameters()).device
    previous_actions: torch.Tensor | None
    if length == 1:
        previous_actions = None
    else:
        action_array = np.asarray(
            [action_histories[index][-(length - 1) :] for index in active_indices],
            dtype=np.int64,
        )[..., None]
        previous_actions = torch.from_numpy(action_array).to(device)
    logits, _ = model(
        torch.from_numpy(states).to(device).float().div_(255.0),
        actions=previous_actions,
        targets=None,
        rtgs=torch.from_numpy(rtgs).to(device),
        timesteps=torch.from_numpy(timesteps).to(device),
    )
    return (
        prediction_from_logits(logits[:, -1], method.action_selection, generator)
        .cpu()
        .numpy()
        .astype(np.int64)
    )


def rollout_paths(output_dir: Path, game: str, method: str, seed: int) -> dict[str, Path]:
    root = result_directories(output_dir)["rollouts"]
    prefix = artifact_prefix(game, method, seed, 100)
    return {
        "metrics": root / f"{prefix}_metrics.json",
        "episodes": root / f"{prefix}_episodes.csv",
        "actions": root / f"{prefix}_action_distribution.csv",
        "sequences": root / f"{prefix}_action_sequences.jsonl",
    }


def evaluate_rollout(
    args: argparse.Namespace,
    output_dir: Path,
    game: str,
    method_name: str,
    seed: int,
    data: ExperimentData,
    device: torch.device,
) -> None:
    paths = rollout_paths(output_dir, game, method_name, seed)
    if all(path.exists() for path in paths.values()) and not args.force:
        print(f"[skip] {game}/{method_name}/seed={seed} rollout 已存在", flush=True)
        return

    from atari_dt.config import MAX_EPISODE_STEPS
    from atari_dt.environment import make_vector_evaluation_env

    method = METHOD_SPECS[method_name]
    game_spec = GAME_SPECS[game]
    model = load_checkpoint_model(
        output_dir, game, method_name, seed, 100, data, device
    )
    evaluation_seeds = list(EVALUATION_SEEDS[: args.eval_episodes])
    env_config = SimpleNamespace(env_id=game_spec.env_id)
    env = make_vector_evaluation_env(env_config, len(evaluation_seeds))
    generator: torch.Generator | None = None
    if method.action_selection == "multinomial":
        generator = torch.Generator(device=device)
        generator.manual_seed(stable_sampling_seed(game, seed, 100, 0, online=True))

    try:
        observations, _ = env.reset(seed=evaluation_seeds)
        observation_histories = [
            [observations[index].copy()] for index in range(len(evaluation_seeds))
        ]
        action_histories: list[list[int]] = [[] for _ in evaluation_seeds]
        return_histories = [[game_spec.target_return] for _ in evaluation_seeds]
        remaining_returns = np.full(
            len(evaluation_seeds), game_spec.target_return, dtype=np.float32
        )
        episode_returns = np.zeros(len(evaluation_seeds), dtype=np.float64)
        episode_lengths = np.zeros(len(evaluation_seeds), dtype=np.int64)
        active = np.ones(len(evaluation_seeds), dtype=bool)
        termination_reasons = ["" for _ in evaluation_seeds]

        # 1. 十局使用相同固定环境 seed，已结束环境的占位动作不进入统计。
        progress_bar = tqdm(
            range(MAX_EPISODE_STEPS),
            desc=f"{game} {method_name} seed={seed} 100% rollout",
            dynamic_ncols=True,
        )
        for timestep in progress_bar:
            active_indices = np.flatnonzero(active)
            if not active_indices.size:
                break
            predicted_actions = predict_online_actions(
                model,
                method,
                observation_histories,
                action_histories,
                return_histories,
                active_indices,
                timestep,
                generator,
            )
            if np.any(predicted_actions < 0) or np.any(
                predicted_actions >= game_spec.action_size
            ):
                raise RuntimeError(f"模型输出非法动作: {predicted_actions}")
            vector_actions = np.zeros(len(evaluation_seeds), dtype=np.int64)
            vector_actions[active_indices] = predicted_actions
            next_observations, rewards, terminated, truncated, _ = env.step(
                vector_actions
            )
            for local_index, env_index in enumerate(active_indices):
                action = int(predicted_actions[local_index])
                reward = float(rewards[env_index])
                action_histories[env_index].append(action)
                episode_returns[env_index] += reward
                episode_lengths[env_index] += 1
                remaining_returns[env_index] -= reward
                if bool(terminated[env_index]) or bool(truncated[env_index]):
                    active[env_index] = False
                    termination_reasons[env_index] = (
                        "real_game_over"
                        if bool(terminated[env_index])
                        else "environment_time_limit"
                    )
                    continue
                observation_histories[env_index].append(
                    next_observations[env_index].copy()
                )
                return_histories[env_index].append(
                    float(remaining_returns[env_index])
                )
                if len(observation_histories[env_index]) > method.context_length:
                    del observation_histories[env_index][0]
                    del return_histories[env_index][0]
            progress_bar.set_postfix(active=int(active.sum()))
        for env_index in np.flatnonzero(active):
            termination_reasons[env_index] = "experiment_safety_limit"
    finally:
        env.close()

    flattened = np.asarray(
        [action for sequence in action_histories for action in sequence], dtype=np.int64
    )
    counts = np.bincount(flattened, minlength=game_spec.action_size)[: game_spec.action_size]
    total_actions = int(counts.sum())
    if total_actions != int(episode_lengths.sum()):
        raise RuntimeError("rollout 动作总数与 episode length 总和不一致")
    action_rows = [
        {
            "game": game,
            "method": method_name,
            "training_seed": seed,
            "checkpoint_percentage": 100,
            "action_id": action,
            "count": int(counts[action]),
            "percentage": float(counts[action] * 100.0 / total_actions),
        }
        for action in range(game_spec.action_size)
    ]
    episode_rows = [
        {
            "game": game,
            "method": method_name,
            "training_seed": seed,
            "episode_id": episode_id,
            "evaluation_seed": evaluation_seed,
            "episode_return": float(episode_returns[episode_id]),
            "episode_length": int(episode_lengths[episode_id]),
            "termination_reason": termination_reasons[episode_id],
        }
        for episode_id, evaluation_seed in enumerate(evaluation_seeds)
    ]
    write_csv(paths["actions"], action_rows)
    write_csv(paths["episodes"], episode_rows)
    with paths["sequences"].open("w", encoding="utf-8") as file:
        for episode_id, sequence in enumerate(action_histories):
            file.write(
                json.dumps(
                    {
                        "game": game,
                        "method": method_name,
                        "training_seed": seed,
                        "episode_id": episode_id,
                        "evaluation_seed": evaluation_seeds[episode_id],
                        "actions": sequence,
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            file.write("\n")
    write_json(
        paths["metrics"],
        {
            "game": game,
            "method": method_name,
            "training_seed": seed,
            "checkpoint_percentage": 100,
            "evaluation_seeds": evaluation_seeds,
            "episode_count": len(evaluation_seeds),
            "mean_return": float(episode_returns.mean()),
            "std_return_across_episodes": float(episode_returns.std(ddof=1)),
            "total_actions": total_actions,
        },
    )
    del model
    torch.cuda.empty_cache()


def mean_and_sample_std(values: Sequence[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    return float(array.mean()), float(array.std(ddof=1)) if len(array) > 1 else 0.0


def consolidate_results(
    output_dir: Path,
    games: Sequence[str],
    methods: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, Path]:
    directories = ensure_result_directories(output_dir)
    summary_root = directories["summaries"]
    offline_rows: list[dict[str, object]] = []
    group_rows: list[dict[str, object]] = []
    loss_rows: list[dict[str, object]] = []
    distribution_rows: list[dict[str, object]] = []
    online_rows: list[dict[str, object]] = []
    long_tail_rows: list[dict[str, object]] = []

    for game in games:
        action_size = GAME_SPECS[game].action_size
        for method in methods:
            for seed in seeds:
                for progress in CHECKPOINT_PROGRESS:
                    action_path = record_path(output_dir, game, method, seed, progress)
                    head_tail_path = group_metric_path(
                        output_dir, game, method, seed, progress
                    )
                    if not action_path.exists() or not head_tail_path.exists():
                        raise FileNotFoundError(
                            f"缺少离线诊断: {game}/{method}/seed={seed}/{progress}%"
                        )
                    for row in read_csv(action_path):
                        offline_rows.append(
                            {
                                "game": game,
                                "method": method,
                                "training_seed": seed,
                                "checkpoint_percentage": progress,
                                **row,
                            }
                        )
                    for row in read_csv(head_tail_path):
                        group_rows.append(
                            {
                                "game": game,
                                "method": method,
                                "training_seed": seed,
                                "checkpoint_percentage": progress,
                                **row,
                            }
                        )

                rollout = rollout_paths(output_dir, game, method, seed)
                if not rollout["metrics"].exists() or not rollout["actions"].exists():
                    raise FileNotFoundError(f"缺少最终 rollout: {game}/{method}/seed={seed}")
                with rollout["metrics"].open(encoding="utf-8") as file:
                    metrics = json.load(file)
                online_rows.append(
                    {
                        "game": game,
                        "method": method,
                        "training_seed": seed,
                        "online_episode_count": metrics["episode_count"],
                        "mean_return_over_online_episodes": metrics["mean_return"],
                        "std_return_across_online_episodes": metrics[
                            "std_return_across_episodes"
                        ],
                    }
                )
                for row in read_csv(rollout["actions"]):
                    distribution_rows.append(
                        {
                            "game": game,
                            "method": method,
                            "training_seed": seed,
                            "action_id": int(row["action_id"]),
                            "Proll": float(row["percentage"]) / 100.0,
                        }
                    )

        for training_method in required_training_methods(methods):
            for seed in seeds:
                epoch_path = (
                    directories["logs"]
                    / f"{artifact_prefix(game, training_method, seed)}_training_epochs.csv"
                )
                for row in read_csv(epoch_path):
                    loss_rows.append(row)

        # 1. P_H/P_T 使用 Head/Tail 内各动作 Pexpert 的算术平均。
        reference = [
            row
            for row in offline_rows
            if row["game"] == game
            and row["method"] == methods[0]
            and int(row["training_seed"]) == seeds[0]
            and int(row["checkpoint_percentage"]) == 100
        ]
        if len(reference) != action_size:
            raise RuntimeError(f"{game} Pexpert 参考表不完整")
        head_values = [float(row["Pexpert"]) for row in reference if row["Group"] == "Head"]
        tail_values = [float(row["Pexpert"]) for row in reference if row["Group"] == "Tail"]
        long_tail_rows.append(
            {
                "game": game,
                "head_mean_pexpert": float(np.mean(head_values)),
                "tail_mean_pexpert": float(np.mean(tail_values)),
                "P_H_over_P_T": float(np.mean(head_values) / np.mean(tail_values)),
            }
        )

    output_paths = {
        "offline": summary_root / "offline_action_metrics.csv",
        "groups": summary_root / "head_tail_checkpoint_metrics.csv",
        "loss": summary_root / "training_epoch_loss.csv",
        "distribution": summary_root / "rollout_action_distribution_by_seed.csv",
        "online_by_seed": summary_root / "online_score_by_training_seed.csv",
        "long_tail": summary_root / "long_tail_degree.csv",
        "online_summary": summary_root / "OnlineScore.csv",
    }
    write_csv(output_paths["offline"], offline_rows)
    write_csv(output_paths["groups"], group_rows)
    write_csv(output_paths["loss"], loss_rows)
    write_csv(output_paths["distribution"], distribution_rows)
    write_csv(output_paths["online_by_seed"], online_rows)
    write_csv(output_paths["long_tail"], long_tail_rows)

    online_summary: list[dict[str, object]] = []
    degree_map = {row["game"]: row["P_H_over_P_T"] for row in long_tail_rows}
    for game in games:
        for method in methods:
            matches = [
                row
                for row in online_rows
                if row["game"] == game and row["method"] == method
            ]
            if len(matches) != 1:
                raise RuntimeError(f"{game}/{method} 应只有一个 training seed 结果")
            result = matches[0]
            # 2. 单训练 seed 时用十局在线回报计算 mean 和 sample std。
            online_summary.append(
                {
                    "game": game,
                    "method": method,
                    "method_label": METHOD_SPECS[method].label,
                    "training_seed_count": 1,
                    "online_episode_count": int(result["online_episode_count"]),
                    "mean_online_score": float(
                        result["mean_return_over_online_episodes"]
                    ),
                    "std_online_score_across_episodes": float(
                        result["std_return_across_online_episodes"]
                    ),
                    "P_H_over_P_T": degree_map[game],
                }
            )
    write_csv(output_paths["online_summary"], online_summary)
    shutil.copyfile(output_paths["online_summary"], output_dir / "OnlineScore.csv")
    return output_paths


def aggregate_rows(
    rows: list[dict[str, str]],
    filters: dict[str, object],
    value_field: str,
) -> tuple[float, float]:
    values = [
        float(row[value_field])
        for row in rows
        if all(str(row[key]) == str(value) for key, value in filters.items())
    ]
    if not values:
        raise ValueError(f"没有匹配汇总数据: {filters}/{value_field}")
    return mean_and_sample_std(values)


def plot_pexpert(
    output_dir: Path, game: str, methods: Sequence[str], seeds: Sequence[int]
) -> None:
    rows = read_csv(result_directories(output_dir)["summaries"] / "offline_action_metrics.csv")
    selected = sorted(
        (
            row
            for row in rows
            if row["game"] == game
            and row["method"] == methods[0]
            and int(row["training_seed"]) == seeds[0]
            and int(row["checkpoint_percentage"]) == 100
        ),
        key=lambda row: int(row["Rank"]),
    )
    values = np.asarray([float(row["Pexpert"]) for row in selected])
    labels = [f"A{row['Action']}" for row in selected]
    colors = ["#4e79a7" if row["Group"] == "Head" else "#e15759" for row in selected]
    figure, axis = plt.subplots(figsize=(max(7.0, len(labels) * 0.58), 5.0))
    axis.bar(np.arange(len(labels)), values, color=colors, edgecolor="black", linewidth=0.45)
    axis.set_xticks(np.arange(len(labels)), labels)
    axis.set_xlabel("Action (sorted by Pexpert)")
    axis.set_ylabel("Probability")
    axis.set_title(f"{GAME_SPECS[game].name} Pexpert Distribution")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    path = result_directories(output_dir)["figures"] / game / "Pexpert_Action.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220)
    plt.close(figure)


def plot_distribution_comparison(
    output_dir: Path,
    game: str,
    method: str,
    seeds: Sequence[int],
) -> None:
    summary_root = result_directories(output_dir)["summaries"]
    offline = read_csv(summary_root / "offline_action_metrics.csv")
    rollouts = read_csv(summary_root / "rollout_action_distribution_by_seed.csv")
    reference = sorted(
        (
            row
            for row in offline
            if row["game"] == game
            and row["method"] == method
            and int(row["training_seed"]) == seeds[0]
            and int(row["checkpoint_percentage"]) == 100
        ),
        key=lambda row: int(row["Rank"]),
    )
    action_ids = [int(row["Action"]) for row in reference]
    pexpert = np.asarray([float(row["Pexpert"]) for row in reference])
    ppred = np.asarray(
        [
            aggregate_rows(
                offline,
                {
                    "game": game,
                    "method": method,
                    "checkpoint_percentage": 100,
                    "Action": action,
                },
                "Ppred",
            )[0]
            for action in action_ids
        ]
    )
    proll = np.asarray(
        [
            aggregate_rows(
                rollouts,
                {"game": game, "method": method, "action_id": action},
                "Proll",
            )[0]
            for action in action_ids
        ]
    )
    x = np.arange(len(action_ids), dtype=np.float64)
    width = 0.25
    figure, axis = plt.subplots(figsize=(max(8.0, len(action_ids) * 0.65), 5.2))
    axis.bar(x - width, pexpert, width, label="Pexpert", color="#4e79a7")
    axis.bar(x, ppred, width, label="Ppred", color="#f28e2b")
    axis.bar(x + width, proll, width, label="Proll", color="#59a14f")
    axis.set_xticks(x, [f"A{action}" for action in action_ids])
    axis.set_xlabel("Action (sorted by Pexpert)")
    axis.set_ylabel("Probability")
    axis.set_title(f"{GAME_SPECS[game].name} {METHOD_SPECS[method].label} Action Distribution")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    path = (
        result_directories(output_dir)["figures"]
        / game
        / f"{method}_Pexpert_Ppred_Proll_Action.png"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220)
    plt.close(figure)


def plot_loss(
    output_dir: Path, game: str, methods: Sequence[str]
) -> None:
    rows = read_csv(result_directories(output_dir)["summaries"] / "training_epoch_loss.csv")
    figure, axis = plt.subplots(figsize=(8.2, 5.2))
    for method in required_training_methods(methods):
        means: list[float] = []
        stds: list[float] = []
        for epoch in range(1, 6):
            mean, std = aggregate_rows(
                rows,
                {"game": game, "method": method, "epoch": epoch},
                "mean_training_loss",
            )
            means.append(mean)
            stds.append(std)
        axis.errorbar(
            np.arange(1, 6),
            means,
            yerr=stds,
            marker=METHOD_MARKERS[method],
            color=METHOD_COLORS[method],
            capsize=3,
            label=METHOD_SPECS[method].label,
        )
    axis.set_xticks(np.arange(1, 6))
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Training Loss")
    axis.set_title(f"{GAME_SPECS[game].name} Training Loss")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    path = result_directories(output_dir)["figures"] / game / "Loss.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220)
    plt.close(figure)


def metric_axis_limits(
    values: Sequence[float], errors: Sequence[float]
) -> tuple[float, float]:
    lower_value = min(value - error for value, error in zip(values, errors))
    upper_value = max(value + error for value, error in zip(values, errors))
    span = upper_value - lower_value
    padding = max(span * 0.1, 0.01)
    lower = max(0.0, lower_value - padding)
    upper = min(1.0, upper_value + padding)
    if upper - lower < 0.05:
        center = (upper + lower) / 2.0
        lower = max(0.0, center - 0.025)
        upper = min(1.0, center + 0.025)
    return lower, upper


def plot_group_metric(
    output_dir: Path,
    game: str,
    methods: Sequence[str],
    group: str,
    metric: str,
    comparison_method: str | None = None,
) -> None:
    rows = read_csv(
        result_directories(output_dir)["summaries"] / "head_tail_checkpoint_metrics.csv"
    )
    figure, axis = plt.subplots(figsize=(8.2, 5.2))
    all_means: list[float] = []
    all_stds: list[float] = []
    plot_methods = (
        ("baseline", comparison_method)
        if comparison_method is not None
        else tuple(methods)
    )
    for method in plot_methods:
        means: list[float] = []
        stds: list[float] = []
        for progress in CHECKPOINT_PROGRESS:
            filters = {
                "game": game,
                "method": method,
                "checkpoint_percentage": progress,
                "Group": group,
            }
            mean, seed_std = aggregate_rows(rows, filters, metric)
            repeat_std, _ = aggregate_rows(rows, filters, f"{metric}Std")
            means.append(mean)
            stds.append(math.hypot(seed_std, repeat_std))
        all_means.extend(means)
        all_stds.extend(stds)
        # 2. 两者离线值相同时，以宽实线铺底和窄虚线叠加同时显示。
        axis.errorbar(
            CHECKPOINT_PROGRESS,
            means,
            yerr=stds,
            color=METHOD_COLORS[method],
            marker=METHOD_MARKERS[method],
            linestyle="--" if method == "outsample" else "-",
            linewidth=3.4 if method == "baseline" else 1.7,
            markersize=8 if method == "baseline" else 6,
            capsize=2,
            label=METHOD_SPECS[method].label,
        )
    axis.set_xticks(CHECKPOINT_PROGRESS, [f"{value}%" for value in CHECKPOINT_PROGRESS])
    axis.set_xlabel("Training Progress")
    axis.set_ylabel(metric)
    # 1. 按当前 Group 的实际范围缩放纵轴，避免曲线被固定 0-1 区间压平。
    axis.set_ylim(*metric_axis_limits(all_means, all_stds))
    title = f"{GAME_SPECS[game].name} {group} {metric}"
    if comparison_method is not None:
        title += f": Baseline vs {METHOD_SPECS[comparison_method].label}"
    axis.set_title(title)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    filename = f"{group}{metric}.png"
    path = result_directories(output_dir)["figures"] / game / filename
    if comparison_method is not None:
        filename = f"{group}{metric}_baseline_vs_{comparison_method}.png"
        path = path.parent / "baseline_comparisons" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220)
    plt.close(figure)


def plot_online_score(
    output_dir: Path, games: Sequence[str], methods: Sequence[str]
) -> None:
    rows = read_csv(result_directories(output_dir)["summaries"] / "OnlineScore.csv")
    scores = {
        (row["game"], row["method"]): float(row["mean_online_score"])
        for row in rows
    }
    emphasis: dict[tuple[str, str], str] = {}
    for game in games:
        distinct_scores = sorted(
            {scores[(game, method)] for method in methods}, reverse=True
        )
        best = distinct_scores[0]
        second = distinct_scores[1] if len(distinct_scores) > 1 else None
        for method in methods:
            score = scores[(game, method)]
            if score == best:
                emphasis[(game, method)] = "bold"
            elif second is not None and score == second:
                emphasis[(game, method)] = "underline"

    cell_text: list[list[str]] = []
    column_labels = ["Method"]
    for game in games:
        game_rows = [row for row in rows if row["game"] == game]
        degree = float(game_rows[0]["P_H_over_P_T"])
        column_labels.append(f"{GAME_SPECS[game].name}\n(PH/PT={degree:.2f})")
    for method in methods:
        cells = [METHOD_SPECS[method].label]
        for game in games:
            row = next(
                row
                for row in rows
                if row["game"] == game and row["method"] == method
            )
            cells.append(
                f"{float(row['mean_online_score']):.2f} ± "
                f"{float(row['std_online_score_across_episodes']):.2f}"
            )
        cell_text.append(cells)

    figure, axis = plt.subplots(figsize=(14.8, 4.25))
    axis.axis("off")
    table_bbox = (0.025, 0.10, 0.95, 0.72)
    table = axis.table(
        cellText=cell_text,
        colLabels=column_labels,
        bbox=table_bbox,
        cellLoc="center",
        colWidths=(0.20, 0.20, 0.20, 0.18, 0.22),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (row_index, column_index), cell in table.get_celld().items():
        cell.set_linewidth(0.0)
        cell.set_facecolor("white")
        cell.get_text().set_fontfamily("DejaVu Serif")
        if row_index == 0:
            cell.get_text().set_weight("bold")
        elif column_index == 0:
            cell.get_text().set_ha("left")
            cell.PAD = 0.08

    for method_index, method in enumerate(methods, start=1):
        for game_index, game in enumerate(games, start=1):
            if emphasis.get((game, method)) == "bold":
                table[(method_index, game_index)].get_text().set_weight("bold")

    # 3. 使用 booktabs 三线表，并为每列第二高的不同分数绘制下划线。
    left, bottom, width, height = table_bbox
    top = bottom + height
    header_bottom = top - height / (len(methods) + 1)
    for y, line_width in ((top, 1.5), (header_bottom, 0.9), (bottom, 1.5)):
        axis.plot(
            (left, left + width),
            (y, y),
            color="black",
            linewidth=line_width,
            transform=axis.transAxes,
            clip_on=False,
        )

    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    for method_index, method in enumerate(methods, start=1):
        for game_index, game in enumerate(games, start=1):
            if emphasis.get((game, method)) != "underline":
                continue
            text_bbox = (
                table[(method_index, game_index)]
                .get_text()
                .get_window_extent(renderer)
                .transformed(axis.transAxes.inverted())
            )
            axis.plot(
                (text_bbox.x0, text_bbox.x1),
                (text_bbox.y0 - 0.006, text_bbox.y0 - 0.006),
                color="black",
                linewidth=0.8,
                transform=axis.transAxes,
                clip_on=False,
            )

    axis.set_title(
        "Online evaluation results (mean ± std)",
        fontfamily="DejaVu Serif",
        fontsize=14,
        pad=10,
    )
    figure_path = result_directories(output_dir)["figures"] / "OnlineScore.png"
    figure.savefig(figure_path, dpi=240, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)
    shutil.copyfile(figure_path, output_dir / "OnlineScore.png")


def compose_png_grid(
    paths: Sequence[Path],
    labels: Sequence[str],
    columns: int,
    output_path: Path,
    cell_size: tuple[int, int] = (960, 620),
) -> None:
    """将各游戏原始图等比例缩放后拼成顶层汇总图。"""

    if len(paths) != len(labels):
        raise ValueError("汇总图路径与标签数量不一致")
    rows = math.ceil(len(paths) / columns)
    label_height = 42
    canvas = Image.new(
        "RGB",
        (columns * cell_size[0], rows * (cell_size[1] + label_height)),
        "white",
    )
    drawer = ImageDraw.Draw(canvas)
    for index, (path, label) in enumerate(zip(paths, labels)):
        if not path.exists():
            raise FileNotFoundError(f"缺少待汇总图片: {path}")
        with Image.open(path) as source:
            image = source.convert("RGB")
            image.thumbnail(cell_size, Image.Resampling.LANCZOS)
        column = index % columns
        row = index // columns
        cell_x = column * cell_size[0]
        cell_y = row * (cell_size[1] + label_height)
        image_x = cell_x + (cell_size[0] - image.width) // 2
        image_y = cell_y + label_height + (cell_size[1] - image.height) // 2
        drawer.text((cell_x + 12, cell_y + 12), label, fill="black")
        canvas.paste(image, (image_x, image_y))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", optimize=True)


def compose_top_level_figures(
    output_dir: Path, games: Sequence[str], methods: Sequence[str]
) -> None:
    """生成与示例文件名一致的跨游戏、跨方法汇总图。"""

    figure_root = result_directories(output_dir)["figures"]
    game_labels = [GAME_SPECS[game].name for game in games]
    compose_png_grid(
        [figure_root / game / "Pexpert_Action.png" for game in games],
        game_labels,
        min(2, len(games)),
        output_dir / "Pexpert_Action.png",
    )
    compose_png_grid(
        [figure_root / game / "Loss.png" for game in games],
        game_labels,
        min(2, len(games)),
        output_dir / "Loss.png",
    )
    for metric in ("Precision", "Recall", "F1"):
        for group in ("Head", "Tail"):
            filename = f"{group}{metric}.png"
            compose_png_grid(
                [figure_root / game / filename for game in games],
                game_labels,
                min(2, len(games)),
                output_dir / filename,
            )
    distribution_paths = [
        figure_root
        / game
        / f"{method}_Pexpert_Ppred_Proll_Action.png"
        for game in games
        for method in methods
    ]
    distribution_labels = [
        f"{GAME_SPECS[game].name} / {METHOD_SPECS[method].label}"
        for game in games
        for method in methods
    ]
    compose_png_grid(
        distribution_paths,
        distribution_labels,
        max(1, len(methods)),
        output_dir / "Pexpert_Ppred_Proll_Action.png",
        cell_size=(760, 500),
    )


def generate_plots(
    output_dir: Path,
    games: Sequence[str],
    methods: Sequence[str],
    seeds: Sequence[int],
) -> None:
    ensure_result_directories(output_dir)
    for game in games:
        plot_pexpert(output_dir, game, methods, seeds)
        for method in methods:
            plot_distribution_comparison(output_dir, game, method, seeds)
        plot_loss(output_dir, game, methods)
        for metric in ("Precision", "Recall", "F1"):
            for group in ("Head", "Tail"):
                plot_group_metric(output_dir, game, methods, group, metric)
                # 3. 保留五方法总览，并额外输出 Baseline 与各方法的两两对比图。
                if "baseline" in methods:
                    for method in methods:
                        if method != "baseline":
                            plot_group_metric(
                                output_dir,
                                game,
                                methods,
                                group,
                                metric,
                                comparison_method=method,
                            )
    plot_online_score(output_dir, games, methods)
    compose_top_level_figures(output_dir, games, methods)


def manifest_payload(
    args: argparse.Namespace, games: Sequence[str], methods: Sequence[str]
) -> dict[str, object]:
    return {
        "games": {game: asdict(GAME_SPECS[game]) for game in games},
        "methods": {method: asdict(METHOD_SPECS[method]) for method in methods},
        "training_seeds": list(args.seeds),
        "evaluation_seeds": list(EVALUATION_SEEDS[: args.eval_episodes]),
        "epochs": args.epochs,
        "checkpoint_progress": list(CHECKPOINT_PROGRESS),
        "offline_dataset": "all_10_training_expert_trajectories",
        "tail_definition": "lowest_frequency_half_of_action_classes",
        "group_metric": "sum_action_level_tp_fp_fn_then_compute_precision_recall_f1",
        "offline_prediction": "multinomial",
        "offline_prediction_repeats": OFFLINE_PREDICTION_REPEATS,
        "long_tail_degree": "mean_head_pexpert_divided_by_mean_tail_pexpert",
        "online_score": "mean_and_sample_std_of_10_online_episode_returns",
    }


def prepare_manifest(
    args: argparse.Namespace, output_dir: Path, games: Sequence[str], methods: Sequence[str]
) -> None:
    expected = manifest_payload(args, games, methods)
    manifest_path = output_dir / "experiment_manifest.json"
    if manifest_path.exists() and args.stage in ("train", "all"):
        with manifest_path.open(encoding="utf-8") as file:
            existing = json.load(file)
        if existing != expected:
            # 3. 配置变化时清理旧协议产物，同配置重跑则保留断点。
            print("[reset] 实验协议已变化，清理旧生成结果", flush=True)
            clean_generated_results(output_dir)
    elif manifest_path.exists():
        with manifest_path.open(encoding="utf-8") as file:
            existing = json.load(file)
        if existing != expected:
            raise RuntimeError("实验协议已变化，请先运行 train/all 阶段覆盖旧结果")
    ensure_result_directories(output_dir)
    write_json(manifest_path, expected)


def validate_args(args: argparse.Namespace) -> tuple[list[str], list[str]]:
    games = [canonical_game(game) for game in args.games]
    methods = list(dict.fromkeys(args.methods))
    if args.epochs != 5:
        raise ValueError("正式协议固定训练 5 个 epoch")
    if args.eval_episodes != 10:
        raise ValueError("正式协议固定每个最终 checkpoint 在线评估 10 局")
    if args.num_steps != 0:
        raise ValueError("正式协议使用全部 10 条 expert trajectory，--num_steps 必须为 0")
    if args.num_workers < 0:
        raise ValueError("--num_workers 不能小于 0")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds 不能重复")
    if len(args.seeds) != 1:
        raise ValueError("正式协议固定使用 1 个 training seed")
    return games, methods


def required_training_methods(methods: Sequence[str]) -> list[str]:
    requested = set(methods)
    sources = {
        METHOD_SPECS[method].checkpoint_source for method in requested
    }
    return [method for method in TRAINING_METHODS if method in sources]


def run_data_stage(
    args: argparse.Namespace,
    output_dir: Path,
    games: Sequence[str],
    methods: Sequence[str],
    stage: str,
) -> None:
    device = configure_device()
    logical_methods = set(methods)
    for game in games:
        print(f"\n===== {stage}: {game} =====", flush=True)
        data = load_game_data(args, game)
        if stage == "train":
            for method in required_training_methods(methods):
                for seed in args.seeds:
                    train_method(
                        args,
                        output_dir,
                        game,
                        method,
                        seed,
                        data,
                        logical_methods,
                    )
            # 1. 训练跳过或中断恢复后，在释放本游戏数据前补齐所有离线 record。
            for method in methods:
                for seed in args.seeds:
                    for progress in CHECKPOINT_PROGRESS:
                        diagnose_checkpoint(
                            output_dir,
                            game,
                            method,
                            seed,
                            progress,
                            data,
                            args.num_workers,
                            device,
                            False,
                        )
        elif stage == "diagnose":
            for method in methods:
                for seed in args.seeds:
                    for progress in CHECKPOINT_PROGRESS:
                        diagnose_checkpoint(
                            output_dir,
                            game,
                            method,
                            seed,
                            progress,
                            data,
                            args.num_workers,
                            device,
                            args.force,
                        )
        elif stage == "rollout":
            for method in methods:
                for seed in args.seeds:
                    evaluate_rollout(
                        args, output_dir, game, method, seed, data, device
                    )
        del data
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    games, methods = validate_args(args)
    output_dir = resolve_path(args.output_dir)
    if args.clean_results:
        if args.stage not in ("train", "all"):
            raise ValueError("--clean_results 只能与 --stage train/all 一起使用")
        clean_generated_results(output_dir)
    prepare_manifest(args, output_dir, games, methods)
    if args.stage == "manifest":
        return

    # 1. all 阶段依次完成训练及离线诊断、最终十局 rollout、汇总和绘图。
    if args.stage in ("train", "all"):
        run_data_stage(args, output_dir, games, methods, "train")
    if args.stage == "diagnose":
        run_data_stage(args, output_dir, games, methods, "diagnose")
    if args.stage in ("rollout", "all"):
        run_data_stage(args, output_dir, games, methods, "rollout")
    if args.stage in ("summarize", "all"):
        consolidate_results(output_dir, games, methods, args.seeds)
    if args.stage in ("plot", "all"):
        generate_plots(output_dir, games, methods, args.seeds)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
