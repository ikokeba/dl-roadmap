"""FID の計算環境を確認するスクリプト（共通基盤B）。

MNIST の「訓練画像」と「テスト画像」どうしの FID を測ります。どちらも本物なので値は小さく（2,000 枚で 10 未満）なるはずです。FID は枚数が少ないほど大きめに出ます。
Inception の重みのダウンロードと GPU 上での計算が動くことを、Phase 12 の前に確かめておきます。

    uv run python scripts/eval_fid.py            # 2,000 枚で確認（数十秒〜数分）
    uv run python scripts/eval_fid.py --n 10000  # 本番と同じ 10,000 枚

自分のモデルの FID は、ノートブックで src.fid.compute_fid を呼んで測ります。
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src を読み込めるようにする

import torch
from torchvision import datasets, transforms

from src.fid import compute_fid
from src.paths import DATA_DIR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2000, help="比較する枚数")
    args = parser.parse_args()

    tf = transforms.Compose([transforms.Pad(2), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
    train = datasets.MNIST(DATA_DIR, train=True, download=True, transform=tf)
    test = datasets.MNIST(DATA_DIR, train=False, download=True, transform=tf)
    test_loader = torch.utils.data.DataLoader(test, batch_size=250, shuffle=True)
    train_iter = iter(torch.utils.data.DataLoader(train, batch_size=250, shuffle=True))

    def sample_fn(b):  # 「生成画像」の代わりに訓練画像を返す
        return next(train_iter)[0][:b]

    fid = compute_fid(test_loader, sample_fn, n=args.n)
    print(f"MNIST 訓練画像 vs テスト画像の FID（{args.n} 枚）: {fid:.2f}")


if __name__ == "__main__":
    main()
