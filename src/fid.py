"""FID（Fréchet Inception Distance）の計算（共通基盤B）。低いほど本物の画像に近い。

このファイルは最初から完成しています。torchmetrics の実装を使い、初回だけ Inception の重みを
自動ダウンロードします（数十MB）。

    from src.fid import compute_fid
    fid = compute_fid(test_loader, lambda n: sample(n), n=10_000)

注意:
- 本物（real_loader）も生成（sample_fn）も、画素値は [−1, 1] で渡す。
- FID は枚数で値が変わる。比較は必ず同じ枚数で行う（標準は 10,000 枚、試行錯誤中は 2,000 枚）。
- 生成は必ず EMA の重みで行う。
"""

import torch
from torchmetrics.image.fid import FrechetInceptionDistance


def to_rgb01(x):  # [-1, 1] → [0, 1]、1チャンネルなら3チャンネルに複製
    x = ((x + 1) / 2).clamp(0, 1)
    return x.repeat(1, 3, 1, 1) if x.shape[1] == 1 else x


@torch.no_grad()
def compute_fid(real_loader, sample_fn, n=10_000, batch=250, device=None):
    """real_loader: (画像, ラベル) を返す DataLoader。sample_fn(batch) は生成画像 (batch, C, H, W) を返す関数。"""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
    seen = 0
    for x, _ in real_loader:                       # 本物（テストデータ）
        x = x[: n - seen]
        fid.update(to_rgb01(x).to(device), real=True)
        seen += len(x)
        if seen >= n:
            break
    made = 0
    while made < n:                                # 生成画像
        b = min(batch, n - made)
        fid.update(to_rgb01(sample_fn(b)).to(device), real=False)
        made += b
    return fid.compute().item()
