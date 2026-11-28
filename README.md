<div align="center">

# 🍎 MiniMind-Mac

**用你自己的 Mac，从零训练一个属于你的小模型 —— 不需要显卡，不需要写代码**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-MPS-b736ff)](https://pytorch.org)
[![macOS](https://img.shields.io/badge/macOS-14%2B-black)](https://www.apple.com/macos/)

基于 72k+ ⭐ 的 [jingyaogong/minimind](https://github.com/jingyaogong/minimind) 改造的 **Mac (Apple Silicon) 专用版**

</div>

---

## 📖 一分钟读懂这个项目

大模型是怎么来的？其实就是四步：**读海量文字（预训练）→ 做大量问答练习（SFT）→ 学会挑更好的回答（对齐）→ 上岗（推理）**。

这个项目让你在 Mac 上**亲手把每一步都跑一遍**，最终得到一个：

- 🗣 **真的能对话**的模型（虽然只有 26M~64M 参数，比 GPT 小几千倍，但"你是谁""天空为什么是蓝色"这类问题对答如流）
- 📂 **属于你自己**的模型权重文件（就几十 MB，放在你硬盘里，随时可以拿去改名字、改语气、微调）
- 🧠 **完全看得懂**的训练代码（纯 PyTorch 手写，没有层层封装，每一行都是教学价值）

> 💡 类比：这就好比"自己动手组装一台电脑"——不是为了比买的更快，而是装完之后你真正理解电脑是怎么工作的。理解了大模型的训练流程，你看 ChatGPT、DeepSeek 的技术报告就能看懂大半。

---

## 🧠 三个概念，先懂再跑

| 概念 | 大白话解释 | 类比 |
|------|-----------|------|
| **预训练 (Pretrain)** | 喂给模型海量文字，让它学会"接下文"。此时它只会续写，还不会对话 | 学生通读全书，会背书但不会答题 |
| **SFT (监督微调)** | 喂给它大量"问题+标准回答"的对话，让它学会一问一答 | 开始做大量练习题，学会答题格式 |
| **DPO / RLHF (对齐)** | 同一个问题给两个回答（好坏各一），让它学会偏好更好的那个 | 对照参考答案，学会分辨答得好不好 |

三个阶段依次进行，**每一步的输出是下一步的输入**。本项目每一步都是一个 Python 脚本，跑一条命令即可。

---

## ✅ 你的 Mac 能跑吗？

**关键认知：小模型训练的瓶颈是"算力"（决定要等多久），不是"内存"** —— 26M 模型连同训练开销只占约 1GB 内存，8GB 内存的 Mac 完全放得下。

| 你的机型 | 内存 | 建议 | 预训练耗时（粗略估计） |
|----------|------|------|------------------------|
| MacBook Neo (A18 Pro) | 8GB | 用 **26M 版**（512/8层）+ 数据子集，见下方[内存分档指南](#-内存分档指南8gb--512gb-全覆盖) | 一晚上 |
| MacBook Air / Pro M1~M2 | 8GB | 同上，26M + 数据子集 | 半天~一晚上 |
| M 系列 16GB | 16GB | 64M 主线（batch 16）；求稳先跑 26M | 26M 数小时 / 64M 一天 |
| M3/M4 Pro 24GB | 24GB | 64M 主线默认参数直接跑；可试 MoE | 64M 半天 |
| M 系列 Max 32GB+ | 32GB+ | 64M / 198M-MoE 随意，batch 还能开更大 | 64M 半天~一天 |

> ⏱ 以上均为"预训练"阶段的估计。后续 SFT / LoRA / DPO 阶段数据量小得多，通常 1~2 小时内完成。
>
> 🎁 好消息：**所有脚本会自动检测你的设备（cuda > mps > cpu）和最合适的精度（bfloat16），全程不需要手动指定任何参数。** 不确定自己该用哪档配置？在仓库根目录跑 `python mac_preset.py`，自动检测内存并输出专属命令（覆盖 8GB → 512GB）。

---

## ⚡ 十分钟上手（心急版）

已经装好 Python 的老手，看这四块就够了；每一步的详细解释在后面章节。

```bash
# ① 装环境
git clone -b mac https://github.com/blackjaxx/minimind.git
cd minimind
pip3 install torch torchvision && pip install -r requirements.txt

# ② 下数据（3 个必需文件，共约 2.9GB，放到 ./dataset/ 下）
modelscope download --dataset gongjy/minimind_dataset \
    pretrain_t2t_mini.jsonl sft_t2t_mini.jsonl dpo.jsonl --local_dir ./dataset

# ③ 训练（cd 进 trainer 目录跑；先预训练、再 SFT）
# 不确定自己该用多大 batch / 哪个模型？先回仓库根目录跑 python mac_preset.py（8GB~512GB 自动分档）
cd trainer
python train_pretrain.py --epochs 2 --batch_size 32 --max_seq_len 768
python train_full_sft.py  --epochs 2 --batch_size 16 --max_seq_len 768

# ④ 和你的模型聊天（回到仓库根目录）
cd ..
python eval_llm.py --load_from ./model --weight full_sft
```

零基础或有任何一步卡住 → 从下面开始一步步来。

---

## 🛠 第一步：安装环境（约 10 分钟）

### 1.1 确认你的系统满足要求

点左上角  → 关于本机，确认：
- **芯片**：Apple M1 / M2 / M3 / M4，或 A 系列（MacBook Neo）
- **macOS 版本 ≥ 14**（旧系统也能跑，会自动用更慢的 float32 精度）

### 1.2 拉代码 + 装依赖

```bash
git clone -b mac https://github.com/blackjaxx/minimind.git   # 下载本仓库（-b mac 指定 Mac 版分支）
cd minimind                                                   # 进入项目目录

pip3 install torch torchvision      # PyTorch：负责"造模型、做计算"的核心库
pip install -r requirements.txt     # 其余依赖：数据处理、分词器、界面展示等
```

> 🍺 装依赖去喝杯咖啡，大约 5~10 分钟。
> 💡 如果下载速度慢，换国内镜像：`pip3 install torch torchvision -i https://mirrors.aliyun.com/pypi/simple`

### 1.3 验证安装是否成功（重要，别跳过）

```bash
python3 -c "import torch; print('MPS 可用:', torch.backends.mps.is_available())"
```

看到 **`MPS 可用: True`** 就说明你的 Mac 可以用 GPU 训练了 ✅。如果是 `False`，请升级 PyTorch：`pip3 install -U torch`。

### 1.4 环境自检（可选但强烈建议）

```bash
python smoke_test_mps.py
```

仓库自带的冒烟测试，1 分钟内跑完 5 项检查（设备选择、精度规则、混合精度上下文、完整训练步、模型生成）。**全部输出 `ALL SMOKE TESTS PASSED ✅` 即代表你的 Mac 可以正常训练**——这也是本仓库所有适配代码的实测依据，详见[实测验证](#-实测验证可复现)章节。

---

## 📦 第二步：下载数据（约 10~30 分钟，取决于网速）

模型是"读"语料读出来的。上游作者已把清洗好的中文语料打包开源，我们只需下载 3 个文件：

| 文件 | 大小 | 用在哪一步 |
|------|------|-----------|
| `pretrain_t2t_mini.jsonl` | 1.2GB | 第①步 预训练（必下） |
| `sft_t2t_mini.jsonl` | 1.6GB | 第②步 SFT（必下） |
| `dpo.jsonl` | 53MB | 第③步 对齐（可选） |

```bash
# 方式 1：ModelScope（国内快，推荐）
pip install modelscope
modelscope download --dataset gongjy/minimind_dataset \
    pretrain_t2t_mini.jsonl sft_t2t_mini.jsonl dpo.jsonl --local_dir ./dataset

# 方式 2：HuggingFace（国际网络）
python -c "from huggingface_hub import hf_hub_download; [hf_hub_download('jingyaogong/minimind_dataset', f, local_dir='./dataset') for f in ['pretrain_t2t_mini.jsonl','sft_t2t_mini.jsonl','dpo.jsonl']]"
```

**数据长什么样？** 打开看一眼（不是必须，但建议感受下"模型的课本"）：

```bash
head -1 dataset/pretrain_t2t_mini.jsonl
# {"text": "空调是一种用于调节室内温度……"}        ← 预训练数据：一整段一整段的知识

head -1 dataset/sft_t2t_mini.jsonl
# {"conversations": [{"role": "user", "content": "你好"},
#                    {"role": "assistant", "content": "你好！很高兴见到你……"}]}
#                                                ← SFT 数据：一问一答的对话
```

> `.jsonl` = 每行一个 JSON 对象的纯文本文件，一行就是一条训练样本。

---

## 🚀 第三步：训练（这一步才是"从零造模型"）

### 3.1 先跑一个 26M 的小模型练手（所有机型都推荐先做这个）

64M/198M 是项目主线，但第一次跑建议用更小的 26M 配置——**不需要改任何代码，只是换个参数**：

```bash
cd trainer

# 顺便切 10 万行数据子集（全量 1.2GB 太多，子集几小时就能看到效果）
head -100000 ../dataset/pretrain_t2t_mini.jsonl > ../dataset/pretrain_subset.jsonl

# 开始预训练！
python train_pretrain.py \
    --hidden_size 512 \        # 模型"脑容量"（26M 配置，主线 64M 是 768）
    --num_hidden_layers 8 \    # 模型层数（26M 配置，上游官方 minimind2-small 即 512/8）
    --batch_size 16 \          # 每次喂多少条样本（8GB 内存机型建议 16）
    --max_seq_len 340 \        # 每条样本最多读多长
    --epochs 2                 # 全部数据读几遍
```

**接下来就是等**。M1 到 M4 各代芯片约 2~8 小时（可用合盖外接的方式挂着跑，注意 Mac 合盖默认睡眠，建议外接显示器或用 [`caffeinate`](#-常见问题-faq) 防休眠）。

### 3.2 训练日志怎么读？（新手必看）

每隔一段会打印一行日志，长这样：

```
Epoch:[1/2](500/12500), loss: 6.8432, logits_loss: 6.8432, aux_loss: 0.0000, lr: 0.00045, epoch_time: 120.3min
```

| 字段 | 含义 | 怎么判断正常 |
|------|------|-------------|
| `loss` | **模型的"错误程度"分数，越低越好** | 从 8~9 起步持续下降就是正常；降到 5 以下模型就初具语言能力 |
| `lr` | 学习率（模型每次修正的"步子大小"），自动变化 | 不用管 |
| `epoch_time` | 这轮还剩多久 | 用来预估总时长 |

> 📉 想要可视化 loss 曲线？加 `--use_wandb` 参数，训练过程会自动上传到 SwanLab 网页，有实时曲线图。
> ⚠️ 如果 loss 变成 `nan` 或卡住不降，见[报错速查表](#-常见报错速查)。

### 3.3 SFT：教模型"说话"

预训练完只会接下文，还不会对话。跑 SFT（同样先切子集）：

```bash
# 还在 trainer 目录下
head -50000 ../dataset/sft_t2t_mini.jsonl > ../dataset/sft_subset.jsonl

python train_full_sft.py \
    --hidden_size 512 --num_hidden_layers 8 \
    --batch_size 16 --max_seq_len 768 --epochs 2
```

这一步基于预训练的权重继续训练（脚本自动加载上一步的结果），1~2 小时搞定。

### 3.4 （可选）DPO：让模型学会"挑好答案"

```bash
python train_dpo.py --hidden_size 512 --num_hidden_layers 8
```

到这里，`../out/` 目录下就有了你自己训出的完整模型权重（每个约 50MB）。

---

## 🧪 第四步：和你的模型对话（见证时刻）

回到仓库根目录：

```bash
cd ..
python eval_llm.py --load_from ./model --weight full_sft --hidden_size 512 --num_hidden_layers 8
```

> ⚠️ `--hidden_size` 和 `--num_hidden_layers` 要和你训练时保持一致（26M 配置就是 512/8），否则会报权重形状错误。

输入 `0` 进自动测试模式，你会看到类似输出：

```
💬: 你有什么特长？
🧠: 我可以回答问题、写东西、翻译语言。虽然我的知识有限，但我很乐意帮忙！
[Speed]: 45.23 tokens/s
```

**它说得傻没关系**——26M 模型大约是一个人类婴儿的"脑容量"，能连贯输出中文句子就说明你的训练成功了 🎉。想让它更聪明？回头用全量数据训 64M 版（去掉 `--hidden_size 512 --num_hidden_layers 8` 即默认 64M 配置）。

---

## 📈 进阶：更多玩法

| 想做什么 | 命令（在 trainer/ 下） | 说明 |
|----------|------------------------|------|
| 中断后续训 | 加 `--from_resume 1` | 自动从上次 checkpoint 继续 |
| 只学某个领域（如医疗问答） | `python train_lora.py` | LoRA：只训练 0.1% 的参数，快速注入新能力 |
| 让强模型教弱模型 | `python train_distillation.py` | 知识蒸馏：用教师模型的输出分布当教材 |
| 对齐人类偏好 | `python train_dpo.py` | DPO/RLHF：好坏回答对比学习 |
| 强化学习 (GRPO/PPO) | `python train_grpo.py` / `train_ppo.py` | 需要额外下载奖励模型，进阶玩法 |
| 想改模型结构 | 看 `model/model_minimind.py` | 全部手写实现，300 行注释详尽，是最好的教材 |
| 完整理论文档 | [上游 README](https://github.com/jingyaogong/minimind) | 模型结构逐层拆解、数据构造、RL 原理 |

---

## 💻 内存分档指南（8GB → 512GB 全覆盖）

**懒人方式**：仓库根目录跑一条命令，自动检测你的机器并输出专属的完整训练命令（预训练/SFT/对话三步，含切数据子集的命令）：

```bash
python mac_preset.py          # 自动检测本机内存与芯片
python mac_preset.py --list   # 只看全档位对照表
```

<details open>
<summary><b>全档位对照表</b>（点击可折叠）</summary>

| 统一内存 | 典型机型 | 推荐模型 | 预训练 batch/累积 | 备选玩法 |
|---------|---------|---------|------------------|---------|
| ≤8GB | MacBook Neo (A18 Pro)、M1/M2 8GB | **26M** (512/8层) | 16 / 4 | 上 16GB 后跑 64M |
| 16GB | M1~M4 各代 16GB | **64M 主线** | 16 / 4 | 求稳先跑 26M |
| 24GB | M3/M4 Pro | **64M 主线** | 32 / 2 | 198M-MoE batch 16 |
| 32~36GB | M2~M4 Max | **64M 主线** | 32 / 1 | 198M-MoE batch 24 |
| 48~64GB | M2~M4 Max | **64M 主线** | 64 / 1 | 198M-MoE batch 32 |
| 96~128GB | M3/M4 Ultra | **198M-MoE** | 64 / 1 | 104M Dense (768/16层) |
| 192~512GB | M2/M3 Ultra | **198M-MoE** | 128 / 1 | 自定义 1024/16层(约250M) |

> 模型配置对照（来自上游官方表格）：26M = `--hidden_size 512 --num_hidden_layers 8`；64M 主线 = 768/8（默认）；104M = 768/16；198M-MoE = 768/8 + `--use_moe 1`。

</details>

**无论哪个档位都适用的三件事**：

1. **训练时关掉大内存应用**——浏览器开 20 个标签能吃掉 3GB+，档位越低影响越大
2. **低档位用数据子集**——8GB 档切 10 万行、16GB 档切 20 万行再预训练，`python mac_preset.py` 输出的命令里已包含切子集命令；高档位（24GB+）直接全量
3. **盯住"内存压力"**——打开"活动监视器" → 内存标签：绿色/黄色 = 安全；变红 = 开始用硬盘当内存了（速度大幅下降），此时调小 `batch_size`、加大 `--accumulation_steps`

> 💡 想知道"为什么 8GB 内存不是瓶颈"？26M 模型权重 + 梯度 + 优化器状态总共不到 0.5GB，决定耗时的是芯片算力。真正的分档意义在于：**帮你把模型规模、batch 大小、数据量三者的搭配选到"这台机器等得起"的程度**。

---

## ❓ 常见问题 FAQ

<details>
<summary><b>训练到一半合盖休眠了怎么办？</b></summary>

外接显示器 + 键盘使用，或在训练命令前加 `caffeinate -i `（如 `caffeinate -i python train_pretrain.py ...`），防止系统休眠。已训练的进度不会丢：重新运行时加 `--from_resume 1` 自动续训。
</details>

<details>
<summary><b>能不能边训练边正常用电脑？</b></summary>

能，但会互相拖慢且风扇狂转。建议睡前/上班时挂机训练。轻度使用（写文档、聊天）影响不大，重度使用（剪视频、开虚拟机）请错开。
</details>

<details>
<summary><b>26M / 64M / 198M-MoE 是什么意思？</b></summary>

模型参数（可理解为"脑容量"，相当于大脑神经元连接数的抽象）的单位。参数越大越聪明但越慢。GPT-4 约 1800B 参数（18000 亿），本项目 26M~198M（0.2 亿~2 亿）——差了十万倍，但训练流程完全一样，所以学习价值完全一样。
</details>

<details>
<summary><b>训完的模型能发给别人用吗？</b></summary>

能。`out/` 目录下的 `.pth` 权重文件就是完整模型（50MB 左右），配合本仓库代码任何 Mac 都能加载对话；也可以用仓库自带的转换脚本转成 HuggingFace 格式发给更多人用。
</details>

<details>
<summary><b>和上游 jingyaogong/minimind 什么关系？</b></summary>

本仓库是它的 fork，**只做 Mac 设备适配，不改任何模型结构和训练逻辑**。所有改动见下方清单。上游有更完整的理论文档，强烈建议对照阅读。
</details>

<details>
<summary><b>8GB 内存为什么"不是瓶颈"？</b></summary>

26M 模型的权重（约 100MB）+ 训练时的梯度、优化器状态、中间激活值总共不到 1.5GB；真正决定耗时的是 GPU 算力（每秒能做多少次乘加运算）。所以 8GB 机型的问题是"要等多久"而不是"能不能跑"。
</details>

---

## 🐞 常见报错速查

| 报错现象 | 原因 | 解决 |
|----------|------|------|
| `No such file or directory: ...jsonl` | 数据没下载或路径不对 | 确认文件在 `dataset/` 下；或给 `--data_path` 传**绝对路径** |
| `MPS 后端不建议 float16` | 精度自动保护 | ✅ 无需处理，已自动切到 bfloat16（这是正常提示不是报错） |
| `加载权重时报 size mismatch` | 推理参数和训练参数不一致 | `eval_llm.py` 加上和训练时相同的 `--hidden_size` `--num_hidden_layers` |
| 进程被杀 / `killed: 9` / 内存压力变红 | 内存不够了 | 调小 `--batch_size`，加大 `--accumulation_steps`（如 8），加 `--num_workers 0` |
| loss 变成 `nan` | 数值溢出（float16 常见） | 加 `--dtype bfloat16` 或 `--dtype float32` |
| HuggingFace 下载超时 | 网络问题 | 用上面的 ModelScope 方式；或 `export HF_ENDPOINT=https://hf-mirror.com` |
| `MPS 可用: False` | PyTorch 版本太旧 | `pip3 install -U torch torchvision` |

其他问题欢迎[提 Issue](https://github.com/blackjaxx/minimind/issues)。

---

## 🔬 实测验证（可复现）

**口说无凭，以下每一条都可以在你自己的 Mac 上复跑**。测试环境：Apple M4 Max / 48GB 统一内存 / macOS / PyTorch 2.15.0 / Python 3.12。

### 验证一：单元冒烟测试（仓库自带，1 分钟跑完）

```bash
python smoke_test_mps.py
```

验证设备选择、精度回退规则、autocast 上下文、模型前向/反向/优化器步进、generate 采样共 5 项。**重点看 [4] 的 loss 数值**：随机初始化模型的 loss 理论值 = ln(词表大小) = ln(6400) ≈ **8.76**，实测 8.79——对上了，说明整条数值计算路径是正确的，而不是"跑起来不报错但算的不对"：

```
[1] pick_device -> mps
[2] resolve_dtype MPS 规则通过: bfloat16 保留 / float16→bfloat16 / float32 保留
[3] make_autocast_ctx 通过
[4] MPS 训练步通过, loss=8.7899 (随机初始化理论值≈8.76), dtype=torch.bfloat16
[5] MPS 生成通过, 输出形状 = (1, 24)
ALL SMOKE TESTS PASSED ✅
```

### 验证二：真实脚本训练（跑的是 `train_pretrain.py` 本体，不是测试桩）

用合成数据（400 行中文短句）在 MPS 上完整跑通预训练脚本，loss 从 8.44 稳定下降到 7.93（随机模型的理论起点是 8.76，说明模型真的在"学习"）：

```
Epoch:[1/1](10/50), loss: 8.4357, logits_loss: 8.4357, aux_loss: 0.0000, lr: 0.00045703, epoch_time: 0.0min
Epoch:[1/1](20/50), loss: 8.2396, ...
Epoch:[1/1](30/50), loss: 8.0575, ...
Epoch:[1/1](40/50), loss: 7.9931, ...
Epoch:[1/1](50/50), loss: 7.9314, ...
```

同时验证了 checkpoint 保存/恢复路径（含 `torch.mps.empty_cache()` 缓存清理），产物正常。

### 验证三：内存分档助手回归（16 个内存值全通过）

`mac_preset.py` 对 4 / 8 / 12 / 16 / 20 / 24 / 28 / 32 / 40 / 48 / 72 / 96 / 128 / 160 / 192 / 512 GB 共 **16 个内存值**逐一回归，各档位输出的模型配置与命令均正确，覆盖 MacBook Neo 8GB 到 M3/M4 Ultra 512GB 全区间。

### 验证四：配置准确性核对

文档中所有模型配置（26M=512/8层、64M=768/8、104M=768/16、198M-MoE=768/8+4experts）逐一对照**上游官方配置表**核实——此前教程中曾误写 26M 为 256/4 层（实际约 5M 参数），已全部修正。

> 💡 在你的 Mac 上跑一遍 `python smoke_test_mps.py`，如果输出和上面一致（loss 数值可能有 ±0.1 的浮点差异），就说明这份适配在你的机器上同样是好的。

---

## 🔧 本仓库相对上游改了什么（15 个文件，+145/-73）

给关心技术细节的人。**所有改动都是"按设备类型自动分支"，CUDA 路径行为与上游完全一致**，已在上游 PR [#965](https://github.com/jingyaogong/minimind/pull/965) 中提交评审：

| 改动 | 解决什么问题 |
|------|-------------|
| 新增 `pick_device()`：所有脚本按 cuda > mps > cpu 自动选设备 | 上游在无显卡的 Mac 上会**静默落到 CPU**（慢几十倍） |
| `resolve_dtype()` 增加 MPS 分支：float16 自动回退 bfloat16 | MPS 对 float16+GradScaler 的缩放算子支持不全（社区 issue #856） |
| 新增 `make_autocast_ctx()`：MPS 统一走 `torch.autocast` | 上游把 MPS 当 CPU 处理，混合精度直接失效 |
| `torch.compile` 在 MPS 上自动关闭 | PyTorch 对 MPS 的 compile 支持有限 |
| DDP (NCCL) 在 Mac 上给出明确报错 | NCCL 仅限 NVIDIA GPU，Mac 上误用 torchrun 时原来报晦涩错误 |
| `pin_memory` 仅 CUDA 启用；缓存清理适配 `torch.mps.empty_cache()` | 低配 Mac 上多进程与锁页内存得不偿失 |
| 推理脚本（eval_llm / webui / api）自动检测 MPS + 转 bfloat16 | Mac 用户开箱即用 |

**刻意未改**：模型核心 `model_minimind.py` 零修改——注意力用的是 PyTorch 原生 SDPA，MPS 原生支持，这正是本项目比依赖 flash-attn 库的项目更适合 Mac 的原因。

**实机验证**：见上方 [🔬 实测验证（可复现）](#-实测验证可复现) 章节——单元冒烟、真实脚本训练、16 档内存回归、配置核对，全部通过且可自行复跑。

---

## 🙏 致谢

原项目的全部设计与实现归属 [jingyaogong/minimind](https://github.com/jingyaogong/minimind) 及其作者，本项目仅做设备适配，遵循相同的 [Apache 2.0 License](./LICENSE)。训练数据集同样来自上游作者的整理与开源。

<div align="center">

**如果这份文档帮你训出了第一个模型，欢迎给[上游](https://github.com/jingyaogong/minimind)和[本仓库](https://github.com/blackjaxx/minimind)各点一个 Star ⭐**

</div>
