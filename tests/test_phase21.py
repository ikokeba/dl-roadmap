"""Phase 21：LoRA（src/lora.py）"""

import pytest
import torch
import torch.nn as nn

from src.lora import LoRALinear, apply_lora, merge_lora


class TinyAttention(nn.Module):        # src/attention.py と同じ層の名前を持つ小さなモデル
    def __init__(self, dim=32):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (nn.Linear(dim, dim) for _ in range(4))

    def forward(self, x):
        return self.out_proj(self.q_proj(x) * self.k_proj(x).sigmoid() + self.v_proj(x))


def test_same_output_right_after_apply():
    base = nn.Linear(32, 16)
    x = torch.randn(4, 32)
    expected = base(x)
    assert torch.allclose(LoRALinear(base, r=8)(x), expected)


def test_trainable_param_count():
    lora = LoRALinear(nn.Linear(32, 16), r=8)
    n = sum(p.numel() for p in lora.parameters() if p.requires_grad)
    assert n == 8 * (32 + 16)


def test_apply_lora_targets_q_and_v():
    model = apply_lora(TinyAttention(), r=4)
    assert isinstance(model.q_proj, LoRALinear) and isinstance(model.v_proj, LoRALinear)
    assert isinstance(model.k_proj, nn.Linear) and not isinstance(model.k_proj, LoRALinear)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n == 2 * 4 * (32 + 32)                  # Q と V の LoRA だけが学習対象


def test_merge_keeps_output():
    model = apply_lora(TinyAttention(), r=4)
    with torch.no_grad():                          # 学習した後の状態をまねて B を動かす
        model.q_proj.B.normal_()
        model.v_proj.B.normal_()
    x = torch.randn(5, 32)
    before = model(x)
    merged = merge_lora(model)
    assert not any(isinstance(m, LoRALinear) for m in merged.modules())
    assert torch.allclose(merged(x), before, atol=1e-5)


@pytest.mark.gpu
def test_apply_lora_to_gpu_model():
    # GPU に載せたモデルに後から適用しても動く（A・B を base と同じデバイスに作る）
    model = apply_lora(TinyAttention().cuda(), r=4)
    assert model(torch.randn(3, 32, device="cuda")).shape == (3, 32)
