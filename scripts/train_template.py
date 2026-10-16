"""長い学習（Phase 12 以降）を .py スクリプトで実行するための雛形。

ノートブックは途中で閉じると学習が止まり、Windows では DataLoader の num_workers>0 も使えません。
数十分以上かかる学習は、この雛形をコピーして scripts/train_phase14.py のように作り、次で実行します。

    uv run python scripts/train_phase14.py
    uv run python scripts/train_phase14.py --resume     # チェックポイントから再開

TensorBoard で経過を見るには、別の PowerShell で uv run tensorboard --logdir runs を実行し、
ブラウザで http://localhost:6006 を開きます。

「TODO」の3か所（データ・モデル・1ステップの損失）を書き換えて使います。
"""

import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src を読み込めるようにする

import torch
from torch.utils.tensorboard import SummaryWriter

from src.paths import CKPT_DIR, RUNS_DIR
from src.utils import count_params, get_device, load_ckpt, save_ckpt, seed_everything, update_ema

EXP_NAME = "phase14_D384_L12_bs128_lr1e-4"   # 実験名には設定を含める


def build_loader(batch_size: int):
    # TODO: Dataset を作り DataLoader を返す（.py なら num_workers=2〜4 が使える）
    raise NotImplementedError


def build_model():
    # TODO: 学習するモデルを返す（例: DiT(img_size=32, patch=4, in_ch=3, dim=384, depth=12, num_heads=6)）
    raise NotImplementedError


def compute_loss(model, batch, device):
    # TODO: 1バッチ分の損失を返す（例: x0 = batch[0].to(device); return diffusion_loss(model, x0, sched)）
    raise NotImplementedError


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    seed_everything(0)
    device = get_device()
    loader = build_loader(args.batch_size)
    model = build_model().to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print(f"パラメータ数: {count_params(model):,}")

    ckpt_path = CKPT_DIR / f"{EXP_NAME}.pt"
    step = load_ckpt(ckpt_path, model, ema, opt, device) if args.resume and ckpt_path.exists() else 0
    writer = SummaryWriter(RUNS_DIR / EXP_NAME)

    model.train()
    while step < args.steps:
        for batch in loader:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = compute_loss(model, batch, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            update_ema(ema, model, args.ema_decay)
            step += 1
            if step % 100 == 0:
                writer.add_scalar("train/loss", loss.item(), step)
            if step % args.save_every == 0 or step == args.steps:
                save_ckpt(ckpt_path, step, model, ema, opt)
                print(f"step {step}: loss {loss.item():.4f}（保存しました）")
            if step >= args.steps:
                break
    writer.close()


if __name__ == "__main__":   # Windows では必須（DataLoader の子プロセスが spawn 方式のため）
    main()
