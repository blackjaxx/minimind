"""
MiniMind Mac 内存分档助手
=========================

自动检测你这台 Mac 的统一内存大小,输出最适合的训练配置(8GB → 512GB 全档位覆盖)。

用法:
    python mac_preset.py            # 自动检测本机
    python mac_preset.py --gb 8     # 模拟某一档位看看建议(如帮朋友查)
    python mac_preset.py --list     # 只打印全档位对照表

零依赖设计:不 import torch,优先用 psutil,缺了就退回系统命令,裸 Python 也能跑。
"""
import argparse
import math
import os
import platform
import subprocess
import sys

# ============================================================
# 档位定义(8GB → 512GB)
# max_gb 为该档位的内存上界(GB),命中第一个满足 total_gb <= max_gb 的档位
# model: 模型配置 | bs/acc/seq: batch_size / 梯度累积 / 序列长度
# ============================================================
TIERS = [
    {
        "max_gb": 10, "tier": "8GB 档", "machines": "MacBook Neo (A18 Pro)、M1/M2 8GB",
        "name": "26M", "hidden_size": 512, "num_hidden_layers": 8,
        "pre_bs": 16, "pre_acc": 4, "pre_seq": 340, "sft_bs": 16, "sft_acc": 1, "sft_seq": 768,
        "workers": 0, "subset": 100000, "sft_subset": 50000,
        "time": "预训练约一晚(数据子集);SFT 1~2 小时",
        "alt": "16GB 后可改跑 64M 主线(batch 16 + accumulation 4)",
        "tips": [
            "训练前关掉浏览器等大内存应用(活动监视器看『内存压力』,绿色/黄色=安全)",
            "务必带 --num_workers 0(脚本已写好):Mac 多进程数据加载会复制内存,8GB 上得不偿失",
        ],
        "moeline": None,
    },
    {
        "max_gb": 20, "tier": "16GB 档", "machines": "M1~M4 的 16GB 机型",
        "name": "64M(主线)", "hidden_size": 768, "num_hidden_layers": 8,
        "pre_bs": 16, "pre_acc": 4, "pre_seq": 768, "sft_bs": 16, "sft_acc": 1, "sft_seq": 768,
        "workers": 2, "subset": 200000, "sft_subset": 80000,
        "time": "预训练约半天~一天;SFT 2~4 小时",
        "alt": "求稳可先跑 26M(batch 32,几乎一小时级)",
        "tips": ["64M 主线效果明显好于 26M,内存余量足够,放心跑"],
        "moeline": None,
    },
    {
        "max_gb": 28, "tier": "24GB 档", "machines": "M3/M4 Pro 24GB",
        "name": "64M(主线)", "hidden_size": 768, "num_hidden_layers": 8,
        "pre_bs": 32, "pre_acc": 2, "pre_seq": 768, "sft_bs": 32, "sft_acc": 1, "sft_seq": 768,
        "workers": 4, "subset": None, "sft_subset": None,
        "time": "预训练约半天;SFT 1~3 小时",
        "alt": None,
        "tips": ["数据可用全量,不必切子集"],
        "moeline": "--batch_size 16 --accumulation_steps 4",
    },
    {
        "max_gb": 40, "tier": "32GB 档", "machines": "M2/M3/M4 Max 32~36GB",
        "name": "64M(主线)", "hidden_size": 768, "num_hidden_layers": 8,
        "pre_bs": 32, "pre_acc": 1, "pre_seq": 768, "sft_bs": 32, "sft_acc": 1, "sft_seq": 768,
        "workers": 4, "subset": None, "sft_subset": None,
        "time": "预训练约半天;SFT 1~3 小时",
        "alt": None,
        "tips": ["64M 默认参数即可,速度取决于芯片代数(M4 比 M1 快约 3~4 倍)"],
        "moeline": "--batch_size 24 --accumulation_steps 2",
    },
    {
        "max_gb": 72, "tier": "48/64GB 档", "machines": "M2/M3/M4 Max 48~64GB",
        "name": "64M(主线)", "hidden_size": 768, "num_hidden_layers": 8,
        "pre_bs": 64, "pre_acc": 1, "pre_seq": 768, "sft_bs": 48, "sft_acc": 1, "sft_seq": 768,
        "workers": 8, "subset": None, "sft_subset": None,
        "time": "预训练约 6~12 小时(M4 Max 实测);SFT 1~3 小时",
        "alt": None,
        "tips": ["内存富余,可同时开蒸馏/RL 等第二组实验"],
        "moeline": "--batch_size 32 --accumulation_steps 2",
    },
    {
        "max_gb": 160, "tier": "96/128GB 档", "machines": "M3/M4 Ultra 96~128GB",
        "name": "198M-MoE", "hidden_size": 768, "num_hidden_layers": 8,
        "pre_bs": 64, "pre_acc": 1, "pre_seq": 768, "sft_bs": 64, "sft_acc": 1, "sft_seq": 768,
        "workers": 8, "subset": None, "sft_subset": None,
        "time": "预训练约 1~2 天(198M 参数 + 全量数据);SFT 半天",
        "alt": "也可跑历史版 104M Dense:--hidden_size 768 --num_hidden_layers 16",
        "tips": ["这个档位内存完全不是瓶颈,建议把 --use_wandb 打开做曲线对比实验"],
        "moeline": "--batch_size 64",
    },
    {
        "max_gb": 9999, "tier": "192GB+ / Ultra 档", "machines": "M2/M3 Ultra 192~512GB",
        "name": "198M-MoE", "hidden_size": 768, "num_hidden_layers": 8,
        "pre_bs": 128, "pre_acc": 1, "pre_seq": 768, "sft_bs": 96, "sft_acc": 1, "sft_seq": 768,
        "workers": 8, "subset": None, "sft_subset": None,
        "time": "瓶颈不再是内存,而是数据规模与芯片算力",
        "alt": "探索更大自定义模型:--hidden_size 1024 --num_hidden_layers 16(约 250M)",
        "tips": [
            "大 batch 会让单步变慢但吞吐更高,可对比 batch 64 vs 128 的 loss 曲线",
            "内存富余到可以蒸馏+DPO+GRPO 多任务并行跑,把机器吃满",
        ],
        "moeline": "--batch_size 128",
    },
]

# 各模型配置的参数量(用于展示,来自上游官方表格)
MODEL_DESC = {
    "26M": "26M(minimind2-small 配置)",
    "64M(主线)": "64M(minimind-3 主线 Dense)",
    "198M-MoE": "198M-A64M(minimind-3-moe,4 experts/top-1)",
}


def get_memory_gb():
    """检测统一内存大小,psutil → sysctl → sysconf 三级回退"""
    try:
        import psutil
        return psutil.virtual_memory().total / 2**30
    except Exception:
        pass
    try:
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5)
        return int(out.stdout.strip()) / 2**30
    except Exception:
        pass
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except Exception:
        raise RuntimeError("无法检测内存大小,请用 --gb N 手动指定")


def get_chip():
    """获取芯片名称,如 'Apple M4 Max'"""
    try:
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5)
        chip = out.stdout.strip()
        if chip:
            return chip
    except Exception:
        pass
    return platform.machine() or "未知芯片"


def pick_tier(total_gb):
    for t in TIERS:
        if total_gb <= t["max_gb"]:
            return t
    return TIERS[-1]


def fmt_model_args(t):
    args = f"--hidden_size {t['hidden_size']} --num_hidden_layers {t['num_hidden_layers']}"
    if t["name"] == "198M-MoE":
        args += " --use_moe 1"
    return args


def print_report(total_gb, tier):
    chip = get_chip()
    line = "─" * 58
    print(f"\n🍎 MiniMind Mac 内存分档检测\n{line}")
    print(f"芯片: {chip}")
    print(f"统一内存: {total_gb:.1f} GB → 分档: {tier['tier']}（典型机型: {tier['machines']}）")
    print(f"推荐模型: {MODEL_DESC[tier['name']]}")
    print(line)

    args = fmt_model_args(tier)
    # ---- 预训练 ----
    subset_cmd = ""
    if tier["subset"]:
        subset_cmd = f"\nhead -{tier['subset']} ../dataset/pretrain_t2t_mini.jsonl > ../dataset/pretrain_subset.jsonl"
    print(f"\n① 预训练{subset_cmd}\n")
    print(f"python train_pretrain.py --epochs 2 --batch_size {tier['pre_bs']} "
          f"--accumulation_steps {tier['pre_acc']} --max_seq_len {tier['pre_seq']} "
          f"--num_workers {tier['workers']} {args}")

    # ---- SFT ----
    sft_subset = ""
    if tier["sft_subset"]:
        sft_subset = f"\nhead -{tier['sft_subset']} ../dataset/sft_t2t_mini.jsonl > ../dataset/sft_subset.jsonl"
    print(f"\n② SFT 监督微调{sft_subset}\n")
    print(f"python train_full_sft.py --epochs 2 --batch_size {tier['sft_bs']} "
          f"--accumulation_steps {tier['sft_acc']} --max_seq_len {tier['sft_seq']} "
          f"--num_workers {tier['workers']} {args}")

    # ---- 对话验证 ----
    print(f"\n③ 与模型对话（在仓库根目录）\n")
    print(f"python eval_llm.py --load_from ./model --weight full_sft {args}")

    print(f"\n{line}")
    print(f"⏱ 预计耗时: {tier['time']}")
    if tier.get("moeline") and tier["name"] != "198M-MoE":
        print(f"🧪 进阶可试: 198M-MoE 版 → 上述命令加 --use_moe 1 {tier['moeline']}")
    elif tier.get("moeline"):
        print(f"🧪 进阶可试: 更大 batch 对比 → 把 batch_size 提到 {tier['pre_bs'] * 2} 观察 loss 曲线差异")
    if tier.get("alt"):
        print(f"💡 备选方案: {tier['alt']}")
    for tip in tier["tips"]:
        print(f"⚠️  {tip}")
    print(f"\n以上命令在 trainer/ 目录下执行: cd trainer 后复制粘贴即可。")
    print(f"说明: 参数量参考上游官方配置表;耗时为粗略估计,随芯片代数(M1→M4)差异较大。\n")


def print_list():
    line = "─" * 58
    print(f"\n📋 全档位对照表(8GB → 512GB)\n{line}")
    print(f"{'内存':<14}{'推荐模型':<18}{'预训练 batch/累积':<20}{'说明'}")
    for t in TIERS:
        rng = f"≤{t['max_gb']}GB" if t["max_gb"] < 9999 else "192GB+"
        bs_str = f"{t['pre_bs']}/{t['pre_acc']}"
        print(f"{rng:<14}{t['name']:<18}{bs_str:<20}{t['machines']}")
    print(f"\n{line}")
    print("自动检测本机: python mac_preset.py\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MiniMind Mac 内存分档助手")
    parser.add_argument("--gb", type=float, default=None, help="模拟指定内存大小(GB),用于查看其他档位")
    parser.add_argument("--list", action="store_true", help="只打印全档位对照表")
    a = parser.parse_args()

    if a.list:
        print_list()
    else:
        total_gb = a.gb if a.gb else get_memory_gb()
        if total_gb < 4:
            print("⚠️ 检测到内存小于 4GB,MiniMind 训练不现实(连系统都不够用),建议用 Kaggle/Colab 免费云端 GPU")
            sys.exit(1)
        print_report(total_gb, pick_tier(total_gb))
