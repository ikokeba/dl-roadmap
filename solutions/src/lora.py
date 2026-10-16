"""【解答】Phase 21：LoRA

h = W x + (α/r)·B A x。W は凍結し、小さな行列 A (r × d_in) と B (d_out × r) だけを学習する。
B を 0 で始めるので、適用直後は元のモデルと出力が完全に一致する（AdaLN-Zero と同じ考え方）。
A まで 0 にすると、B の勾配（A x に比例）も A の勾配（B に比例）も 0 になり、学習が始まらない。
"""

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16):
        super().__init__()
        self.base = base.requires_grad_(False)                          # 元の重みは凍結
        # base と同じデバイス・型で作る（GPU に載せたモデルに後から適用しても動くように）
        kw = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.A = nn.Parameter(torch.randn(r, base.in_features, **kw) * 0.01)  # 小さな乱数
        self.B = nn.Parameter(torch.zeros(base.out_features, r, **kw))        # ゼロ
        self.scale = alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)    # 低ランクの差分を足す


def _replace_children(model: nn.Module, should_replace, make) -> nn.Module:
    """model の中を探し、条件に合う子モジュールを make(子) に差し替える。"""
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if should_replace(name, child):
                setattr(parent, name, make(child))
    return model


def apply_lora(model: nn.Module, targets=("q_proj", "v_proj"), r: int = 8, alpha: float = 16) -> nn.Module:
    """全パラメータを凍結してから、名前が targets で終わる Linear を LoRALinear に置き換える。"""
    model.requires_grad_(False)
    return _replace_children(
        model,
        lambda name, m: isinstance(m, nn.Linear) and name.endswith(tuple(targets)),
        lambda m: LoRALinear(m, r, alpha),
    )


@torch.no_grad()
def merge_lora(model: nn.Module) -> nn.Module:
    """W' = W + scale·B A を重みに持つ普通の Linear に戻す。推論時の追加計算がなくなる。"""
    def merged(m: LoRALinear) -> nn.Linear:
        lin = nn.Linear(m.base.in_features, m.base.out_features, bias=m.base.bias is not None)
        lin = lin.to(m.base.weight.device, m.base.weight.dtype)
        lin.weight.copy_(m.base.weight + m.scale * m.B @ m.A)
        if m.base.bias is not None:
            lin.bias.copy_(m.base.bias)
        return lin
    return _replace_children(model, lambda name, m: isinstance(m, LoRALinear), merged)
