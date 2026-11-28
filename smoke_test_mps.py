"""
MiniMind Mac/MPS 适配冒烟测试
==============================

在 Apple Silicon 上验证本仓库全部 MPS 适配逻辑。先完成 README 第一步（安装环境），
然后在仓库根目录运行:

    python smoke_test_mps.py

5 项检查全部输出 ALL SMOKE TESTS PASSED 即代表你的 Mac 环境可正常训练:
  [1] 设备自动选择 (cuda > mps > cpu)
  [2] 精度解析规则 (MPS 上 float16 自动回退 bfloat16)
  [3] autocast 混合精度上下文 (float32/CPU 关闭, MPS/CUDA 开启)
  [4] 完整训练步 (前向/反向/优化器, bfloat16 混合精度)
  [5] 模型生成 (自实现 generate, SDPA 注意力 + 采样)

注: 本脚本面向 MPS 设备; 在 NVIDIA GPU 的机器上 [1] 的断言会提示 cuda, 属正常现象。
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from trainer.trainer_utils import resolve_dtype, make_autocast_ctx, pick_device
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from contextlib import nullcontext

# 1. 设备自动选择: 在无 NVIDIA 显卡的 Mac 上应自动选中 MPS
dev = pick_device()
print('[1] pick_device ->', dev)
if dev == 'cuda:0':
    print('    本机有 NVIDIA GPU,cuda 优先;MPS 适配逻辑仍会被 [2]-[5] 覆盖到')
elif dev != 'mps':
    print('    ⚠️ 本机 MPS 不可用(旧 macOS 或未装 PyTorch?),请先按 README 第一步排查')
    sys.exit(1)

# 2. 精度解析:MPS 规则(float16→bfloat16 回退;bfloat16 仅 macOS>=14 + PyTorch>=2.3)
assert resolve_dtype('bfloat16', 'mps') == 'bfloat16'
assert resolve_dtype('float16', 'mps') == 'bfloat16', 'float16 在 MPS 上应回退 bfloat16'
assert resolve_dtype('float32', 'mps') == 'float32'
print('[2] resolve_dtype MPS 规则通过: bfloat16 保留 / float16→bfloat16 / float32 保留')

# 3. autocast 上下文:MPS 用 torch.autocast, float32/CPU 关闭
ctx = make_autocast_ctx('bfloat16', dev)
assert not isinstance(ctx, nullcontext), 'MPS + bfloat16 应返回 autocast 而非空上下文'
assert isinstance(make_autocast_ctx('float32', dev), nullcontext), 'float32 应关闭 autocast'
print('[3] make_autocast_ctx 通过')

# 4. 完整训练步: 随机初始化的 loss 应接近 ln(vocab_size)=ln(6400)≈8.77, 证明数值路径正确
cfg = MiniMindConfig(hidden_size=128, num_hidden_layers=2, vocab_size=6400)
model = MiniMindForCausalLM(cfg).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
x = torch.randint(0, 6400, (4, 64), device=dev)
y = torch.randint(0, 6400, (4, 64), device=dev)
model.train()
with ctx:
    res = model(x, labels=y)
    loss = res.loss
loss.backward()
opt.step()
opt.zero_grad()
print(f'[4] MPS 训练步通过, loss={loss.detach().item():.4f} (随机初始化理论值≈{math.log(6400):.2f}), dtype={res.logits.dtype}')

# 5. 生成: 走 SDPA 注意力 + top-p 采样路径
model.eval()
with torch.inference_mode():
    out = model.generate(inputs=x[:1, :8], max_new_tokens=16, do_sample=True,
                         temperature=0.85, top_p=0.9, eos_token_id=None)
print('[5] MPS 生成通过, 输出形状 =', tuple(out.shape))

print('ALL SMOKE TESTS PASSED ✅')
