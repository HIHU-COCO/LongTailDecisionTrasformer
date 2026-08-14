# LongTail Decision Transformer

本项目在 Minari Atari `expert-v0` 离线数据集上比较五种 Decision Transformer 动作策略，重点分析长尾动作学习、重复动作抑制以及在线 rollout 表现。

默认实验覆盖以下游戏：

- Breakout
- Qbert
- Pong
- Seaquest

默认比较以下方法：

| 方法 | 上下文长度 | 训练或推理策略 |
| --- | ---: | --- |
| Baseline | 10 | 均匀采样和标准交叉熵 |
| DT K=50 | 50 | 更长的上下文窗口 |
| SCOPE | 10 | 对动作熵最高的 15% 窗口使用 3 倍采样权重 |
| Game-TARS | 10 | 按连续重复动作长度衰减逐 token 损失权重 |
| OutSample | 10 | 复用 Baseline checkpoint，按动作分布进行多项式采样 |

## 目录结构

```text
.
├── run.sh                       # 默认实验入口
├── run_my_dt_atari.py           # 训练、诊断、rollout、汇总和绘图
├── create_minari_dataset.py     # Minari 数据加载与预处理
├── requirements.txt             # 除 PyTorch 外的已验证依赖
├── atari_dt/                    # Atari 在线评估环境
├── mingpt/                      # Decision Transformer 模型
└── test_run_my_dt_atari.py      # 轻量回归测试
```

数据集、checkpoint 和实验结果不会提交到 Git。

## 环境要求

- Linux
- Python 3.10
- NVIDIA GPU
- 支持当前 CUDA 版本的 PyTorch
- 建议至少预留 2 GB 磁盘空间存放数据和实验产物

本项目已在以下主要版本上验证：

```text
Python 3.10.8
PyTorch 2.5.1+cu118
Minari 0.5.3
Gymnasium 1.3.0
ALE-py 0.12.0
NumPy 2.2.6
```

训练、离线诊断和在线 rollout 都要求 CUDA。仅生成 manifest、汇总已有结果或重新绘图时不需要 GPU。

## 安装

克隆仓库并进入项目目录：

```bash
git clone git@github.com:HIHU-COCO/LongTailDecisionTrasformer.git
cd LongTailDecisionTrasformer
```

创建虚拟环境：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

先安装与本机 CUDA 匹配的 PyTorch，再安装其余依赖：

```bash
python -m pip install torch
python -m pip install -r requirements.txt
```

确认 PyTorch 能识别 GPU：

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

最后一行必须输出 `True`，否则正式实验会直接终止。

## 下载数据

项目使用以下 4 个 Minari 数据集：

```text
atari/breakout/expert-v0
atari/qbert/expert-v0
atari/pong/expert-v0
atari/seaquest/expert-v0
```

下面的命令将数据下载到仓库内的 `data/atari/`：

```bash
export DATA_DIR="$PWD/data/atari"
export MINARI_DATASETS_PATH="$DATA_DIR"
export MINARI_REMOTE="hf://farama-minari"
mkdir -p "$DATA_DIR"

minari download atari/breakout/expert-v0
minari download atari/qbert/expert-v0
minari download atari/pong/expert-v0
minari download atari/seaquest/expert-v0
```

检查本地数据：

```bash
minari list local
```

正常情况下应列出 4 个数据集，每个数据集包含 10 个 expert episodes。数据总大小约为 359 MB。

## 运行完整实验

`run.sh` 是推荐入口。确认虚拟环境已激活，并执行：

```bash
DATA_DIR="$PWD/data/atari" bash run.sh
```

默认会依次执行：

1. 训练 4 种需要独立权重的方法，并保存 `0%`、`20%`、`40%`、`60%`、`80%` 和 `100%` checkpoint。
2. 对全部 checkpoint 计算离线动作分类和 Head/Tail 指标。
3. 使用最终 checkpoint 对每个方法进行 10 局在线 rollout。
4. 汇总 CSV 结果。
5. 生成对比图。

默认配置为 4 个游戏、5 种方法、训练 seed `123`、5 个 epoch。OutSample 不单独训练，会复用 Baseline checkpoint。

可以通过 `OUTPUT_DIR` 修改结果目录：

```bash
DATA_DIR="$PWD/data/atari" OUTPUT_DIR="$PWD/outputs" bash run.sh
```

## 分阶段运行和断点恢复

通过 `STAGE` 选择阶段：

| STAGE | 功能 |
| --- | --- |
| `manifest` | 只生成实验协议文件 |
| `train` | 训练并补齐所有 checkpoint 的离线诊断结果 |
| `diagnose` | 重新计算已有 checkpoint 的离线指标 |
| `rollout` | 使用最终 checkpoint 进行在线评估 |
| `summarize` | 汇总已有 CSV 和 JSON 结果 |
| `plot` | 根据已有汇总结果重新绘图 |
| `all` | 按顺序执行完整流程，默认值 |

例如，只从 rollout 阶段继续：

```bash
DATA_DIR="$PWD/data/atari" STAGE=rollout bash run.sh
```

程序默认跳过已经完整生成的 checkpoint 和结果，因此中断后直接重新执行同一命令即可继续。

强制重新计算当前阶段：

```bash
DATA_DIR="$PWD/data/atari" STAGE=rollout FORCE=1 bash run.sh
```

清空当前协议的可重建结果并从头训练：

```bash
DATA_DIR="$PWD/data/atari" STAGE=train CLEAN_RESULTS=1 bash run.sh
```

`CLEAN_RESULTS=1` 只能与 `STAGE=train` 或默认的 `STAGE=all` 一起使用。

调整 DataLoader worker 数量：

```bash
DATA_DIR="$PWD/data/atari" NUM_WORKERS=8 bash run.sh
```

## 运行部分游戏或方法

`run.sh` 固定运行完整实验矩阵。若只想运行部分组合，可以直接调用 Python 入口。例如，只运行 Breakout 的 Baseline 和 SCOPE：

```bash
python run_my_dt_atari.py \
  --stage all \
  --games breakout \
  --methods baseline scope \
  --seeds 123 \
  --epochs 5 \
  --eval_episodes 10 \
  --num_workers 4 \
  --data_dir_prefix "$PWD/data/atari" \
  --output_dir "$PWD/my_results"
```

正式协议固定使用 5 个 epoch、1 个训练 seed、全部 10 条 expert trajectories，以及每个最终 checkpoint 10 局在线评估。

## 输出文件

默认输出到 `my_results/`：

```text
my_results/
├── checkpoints/       # 各训练进度的模型权重
├── logs/              # epoch 和 step 级训练日志
├── records/           # 离线动作分类与 Head/Tail 指标
├── offline_repeats/   # 多次离线采样的混淆矩阵
├── rollouts/          # 在线回报、动作分布和动作序列
├── summaries/         # 跨游戏和方法的汇总表
├── figures/           # 分游戏图表
└── experiment_manifest.json
```

根目录还会生成 `Loss.png`、`OnlineScore.png`、`HeadPrecision.png`、`TailRecall.png` 等总览图。

## 测试

运行轻量回归测试：

```bash
python -m unittest test_run_my_dt_atari
```

检查 shell 入口语法：

```bash
bash -n run.sh
```

测试不会启动完整训练。

## 说明

本项目基于 Decision Transformer 和 minGPT 的 Atari 实现扩展，相关代码遵循仓库中的 MIT License。Minari 数据集和 Atari ROM 的许可由各自项目管理，使用和分发时请遵守对应条款。
