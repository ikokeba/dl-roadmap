"""ロードマップで使う画像データセットと事前学習済みの重みを、まとめて先にダウンロードする。

    uv run python scripts/download_datasets.py            # MNIST・CIFAR-10・SVHN（約0.7GB）
    uv run python scripts/download_datasets.py --all      # 上記＋FID の Inception 重み＋CLIP（約0.7GB 追加）

各 Phase のノートブックでも自動でダウンロードされるので、実行は必須ではありません。
通信が不安定な環境や、学習中に待ちたくない場合に使います。
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src を読み込めるようにする

from torchvision import datasets

from src.paths import DATA_DIR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="FID 用の Inception と CLIP もダウンロードする")
    args = parser.parse_args()

    print("MNIST（Phase 4・8・12・15）")
    datasets.MNIST(DATA_DIR, train=True, download=True)
    datasets.MNIST(DATA_DIR, train=False, download=True)
    print("CIFAR-10（Phase 14・16・17〜20）")
    datasets.CIFAR10(DATA_DIR, train=True, download=True)
    datasets.CIFAR10(DATA_DIR, train=False, download=True)
    print("SVHN（Phase 21）")
    datasets.SVHN(DATA_DIR / "svhn", split="train", download=True)

    if args.all:
        print("FID 用の Inception の重み")
        from torchmetrics.image.fid import FrechetInceptionDistance
        FrechetInceptionDistance(feature=2048)
        print("CLIP のテキストエンコーダ（Phase 20）")
        from transformers import CLIPTextModel, CLIPTokenizer
        CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32")
    print("完了")


if __name__ == "__main__":
    main()
