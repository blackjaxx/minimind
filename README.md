<div align="center">

# 🍎 MiniMind-Mac

**在 Apple Silicon (M 系芯片) 上从 0 训练你的 64M 小模型，无需 NVIDIA 显卡**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-MPS-b736ff)](https://pytorch.org)
[![macOS](https://img.shields.io/badge/macOS-14%2B-black)](https://www.apple.com/macos/)

基于 [jingyaogong/minimind](https://github.com/jingyaogong/minimind) 的 Apple Silicon 适配版

</div>

---

## 这是什么

[MiniMind](https://github.com/jingyaogong/minimind)（72k+ ⭐）是最知名的开源 LLM 从零训练教学项目：纯 PyTorch 实现、结构对齐 Qwen3（RMSNorm / SwiGLU / RoPE / GQA），完整覆盖 Pretrain → SFT → 蒸馏 → LoRA → RLHF/RLAIF 全流程。

但原版针对 CUDA 优化，Mac 用户直接跑会遇到：**设备静默回退到 CPU、MPS 上混合精度不兼容、flash-attn 缺失**等问题。

**本仓库把这些问题全部修好**——在 M 系芯片上通过 MPS 后端开箱即用，已在 **M4 Max (48GB) + PyTorch 2.15** 上实测完整跑通预训练。

## 相对上游的修改（15 个文件，+145/-73）

| 类别 | 修改 |
|------|------|
| 设备选择 | 新增 `pick_device()`，所有脚本按 **cuda > mps > cpu** 自动选择（原版在 Mac 上会静默落到 CPU） |
| 精度 | `float16` 在 MPS 上自动回退 `bfloat16`（MPS 对 float16+GradScaler 缩放算子支持不全）；旧系统回退 `float32` |
| 混合精度上下文 | 新增 `make_autocast_ctx()`，MPS 不再被当作 CPU 而关闭混合精度 |
| torch.compile | MPS 后端支持有限，训练脚本中自动关闭 |
| DDP | NCCL 仅限 NVIDIA GPU，Mac 上误用 torchrun 时给出明确报错 |
| 数据加载 | `pin_memory` 仅在 CUDA 上启用 |
| 推理 | `eval_llm.py` / `web_demo.py` / API 服务自动检测 MPS，权重转 bfloat16 |
| 未改动 | `model_minimind.py` 无需修改——注意力用 PyTorch 原生 SDPA，MPS 原生支持 |

> 完整技术细节见 [Release 说明](https://github.com/blackjaxx/minimind/releases/tag/mac-mps-v1.0) 与提交记录。

## 环境要求

| 项目 | 要求 |
|------|------|
| 芯片 | Apple Silicon（M1 及以上） |
| 系统 | macOS ≥ 14（bfloat16 支持） |
| PyTorch | ≥ 2.3 |
| Python | ≥ 3.10 |

```bash
# 克隆本仓库并安装依赖
git clone -b mac https://github.com/blackjaxx/minimind.git
cd minimind
pip3 install torch torchvision          # MPS 版 PyTorch
pip install -r requirements.txt
```

## 下载训练数据

数据集地址：[ModelScope](https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files) | [HuggingFace](https://huggingface.co/datasets/jingyaogong/minimind_dataset/tree/main)
（无需全部下载，只取必需的 3 个文件，放到 `./dataset/` 目录）

```bash
./dataset/
├── pretrain_t2t_mini.jsonl (1.2GB) ✨ 预训练
├── sft_t2t_mini.jsonl     (1.6GB) ✨ SFT
└── dpo.jsonl               (53MB)  可选：DPO/RLHF
```

Mac 一键下载（任选其一）：

```bash
# 方式1：modelscope
modelscope download --dataset gongjy/minimind_dataset pretrain_t2t_mini.jsonl sft_t2t_mini.jsonl dpo.jsonl --local_dir ./dataset
# 方式2：huggingface
pip install huggingface_hub
python -c "from huggingface_hub import hf_hub_download; [hf_hub_download('jingyaogong/minimind_dataset', f, local_dir='./dataset') for f in ['pretrain_t2t_mini.jsonl','sft_t2t_mini.jsonl','dpo.jsonl']]"
```

## 训练流程（Mac 单设备，直接 python 即可）

所有脚本**自动选择 MPS + bfloat16，无需手动指定 `--device`**。在 `trainer/` 目录下执行：

```bash
cd trainer

# ① 预训练（必须）
python train_pretrain.py --epochs 2 --batch_size 32 --max_seq_len 768

# ② SFT 监督微调（必须，基于预训练权重）
python train_full_sft.py --epochs 2 --batch_size 16 --max_seq_len 768

# ③ 可选阶段
python train_lora.py            # LoRA 微调（纯手写实现）
python train_distillation.py    # 白盒蒸馏
python train_dpo.py             # DPO / RLHF 偏好对齐

# 断点续训：加 --from_resume 1 自动检测并续训
```

M4 Max 实测速度参考：64M 模型预训练全流程约 **6~12 小时**（约为 RTX 3090 的 1/4~1/3 速度）；SFT / LoRA / DPO 等后续阶段快得多。

## 推理验证

在仓库根目录：

```bash
# CLI 对话（基于自己训练的权重）
python eval_llm.py --load_from ./model --weight full_sft

# WebUI（可选）
pip install streamlit
cp -r minimind-3 ./scripts/minimind-3   # 或使用 ./out 下自己训的权重
cd scripts && streamlit run web_demo.py
```

## 已知限制

- `torch.compile` 在 MPS 后端被自动关闭（PyTorch 对 MPS compile 支持有限）
- DDP 多卡训练不可用（NCCL 仅限 NVIDIA GPU），Mac 上单设备直接运行
- 32GB 以下内存机型建议调小 `batch_size` 并增大 `--accumulation_steps` 保持有效 batch

## 常见问题

<details>
<summary><b>想强制用 CPU 或指定设备？</b></summary>

```bash
python train_pretrain.py --device cpu           # 强制 CPU
python train_pretrain.py --device mps           # 强制 MPS
python train_pretrain.py --dtype float32        # 关闭混合精度（更稳但更慢）
```
</details>

<details>
<summary><b>训练速度能接受吗？</b></summary>

预训练最耗时（数据量大）。M4 Max 跑 `pretrain_t2t_mini` 全流程约半天；如果只是学习目的，可以用 `--max_seq_len 340` 或减少 `--epochs` 快速走通流程。SFT/LoRA/DPO 数据量小，1~2 小时内均可完成。
</details>

<details>
<summary><b>和上游仓库什么关系？</b></summary>

本仓库是上游的 fork，**只做设备适配，不改任何模型结构与训练逻辑**。上游的完整文档（模型结构详解、数据集处理、RL 算法原理等）请见 [jingyaogong/minimind](https://github.com/jingyaogong/minimind)。所有适配在 `master` 分支同步维护，本 `mac` 分支额外提供 Mac 专用 README。
</details>

---

<div align="center">

原项目的全部设计与实现归属 [jingyaogong/minimind](https://github.com/jingyaogong/minimind) 及其作者
本项目仅做设备适配，遵循相同的 [Apache 2.0 License](./LICENSE)

</div>
