"""Phase 21：LoRA（Low-Rank Adaptation）による微調整。

`uv run pytest tests/test_phase21.py -v` を通します。

h = W x + (α / r) · B A x、A ∈ R^{r × d_in}、B ∈ R^{d_out × r}、B の初期値は 0
（→ 適用直後は元の層と出力が完全に一致する）
"""

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """nn.Linear を包み、元の重みを凍結して低ランクの差分だけを学習する。

    属性の約束: self.base（元の nn.Linear、requires_grad=False）、self.A、self.B（nn.Parameter）、self.scale = alpha / r
    学習可能なパラメータ数は r × (in_features + out_features) になる。
    注意: A と B は base と同じデバイスに作る（torch.randn(..., device=base.weight.device)）。
          GPU に載せたモデルに apply_lora すると、CPU に作った A・B との計算でエラーになる。
    """

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def apply_lora(model: nn.Module, targets=("q_proj", "v_proj"), r: int = 8, alpha: float = 16) -> nn.Module:
    """model の全パラメータを凍結し、名前が targets のいずれかで終わる nn.Linear を LoRALinear に置き換える。

    既定では Attention の Q・V（src/attention.py の q_proj・v_proj）に適用する。
    置き換えた model を返す（その場で書き換えてよい）。オプティマイザには requires_grad=True のパラメータだけを渡す。
    """
    raise NotImplementedError


@torch.no_grad()
def merge_lora(model: nn.Module) -> nn.Module:
    """model 内の LoRALinear をすべて、W + scale · B A を重みに持つ通常の nn.Linear に置き換える。

    統合（merge）の前後で出力が変わらないこと。置き換えた model を返す。
    """
    raise NotImplementedError
