"""【解答用】ノートブックで繰り返し使う道具。

Phase 3〜12 でノートブックに書いた学習ループを関数にまとめたもの。Phase 12 以降の解答はこれを使う。
学習済みのチェックポイントがあれば読み込んで学習を省略するので、ノートブックを再実行しても学習し直さない。
"""

import copy
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.utils import make_grid

from src.utils import update_ema


def infinite(loader):
    """DataLoader を何周でも回し続けるイテレータ（ステップ数で学習を区切るときに使う）。"""
    while True:
        for batch in loader:
            yield batch


def train_loop(model, loader, loss_fn, steps, lr=1e-4, ema_decay=0.9999, ckpt_path=None, device="cuda",
               amp=True, grad_clip=1.0, log_every=1000, params=None, save_every=10000):
    """ステップ数を決めて学習する汎用ループ（AdamW・bf16 混合精度・EMA・チェックポイント）。

    loss_fn(model, batch) -> スカラーの損失。params を渡すと、そのパラメータだけを学習する（LoRA 用）。
    ckpt_path が既にあれば読み込んで学習を省略する。途中経過は ckpt_path に「.partial」を付けて
    save_every ステップごとに保存し、止まっても続きから再開する。
    戻り値: (model, ema, 損失の履歴, 学習時間[秒])
    """
    model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False) if ema_decay else None
    if ckpt_path is not None and Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        if ema is not None and "ema" in ck:
            ema.load_state_dict(ck["ema"])
        model.eval()
        print(f"学習済みのチェックポイントを読み込みました: {Path(ckpt_path).name}（{ck['step']:,} ステップ）")
        return model, ema, ck.get("losses", []), ck.get("train_sec", float("nan"))
    opt = torch.optim.AdamW(params if params is not None else model.parameters(), lr=lr)
    losses, start, prev_sec = [], 0, 0.0
    partial = Path(str(ckpt_path) + ".partial") if ckpt_path is not None else None
    if partial is not None and partial.exists():                      # 途中から再開
        ck = torch.load(partial, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        if ema is not None:
            ema.load_state_dict(ck["ema"])
        losses, start, prev_sec = ck["losses"], ck["step"], ck["train_sec"]
        print(f"途中から再開します（{start:,} ステップ目）")

    def state(step, sec):
        st = {"step": step, "model": model.state_dict(), "losses": losses, "train_sec": sec}
        if ema is not None:
            st["ema"] = ema.state_dict()
        return st

    it, t0 = infinite(loader), time.time()
    model.train()
    for step in range(start + 1, steps + 1):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp and str(device) != "cpu"):
            loss = loss_fn(model, next(it))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        if ema is not None:
            update_ema(ema, model, ema_decay)
        losses.append(loss.item())
        if step % log_every == 0 or step == steps:
            print(f"step {step:>7,} | loss {np.mean(losses[-log_every:]):.4f} | {(prev_sec + time.time() - t0) / 60:.1f} 分",
                  flush=True)
        if partial is not None and step % save_every == 0 and step < steps:
            partial.parent.mkdir(parents=True, exist_ok=True)
            torch.save({**state(step, prev_sec + time.time() - t0), "opt": opt.state_dict()}, partial)
    train_sec = prev_sec + time.time() - t0
    model.eval()
    if ckpt_path is not None:
        Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(state(steps, train_sec), ckpt_path)
        if partial.exists():
            partial.unlink()
    return model, ema, losses, train_sec


def plot_losses(losses, title="Loss", smooth=200):
    """損失の履歴を移動平均でなめらかにして描く。"""
    l = np.asarray(losses)
    if len(l) > smooth:
        l = np.convolve(l, np.ones(smooth) / smooth, mode="valid")
    plt.figure(figsize=(7, 3)); plt.plot(l); plt.yscale("log"); plt.xlabel("ステップ"); plt.title(title)
    plt.grid(alpha=0.3); plt.show()


def show_images(imgs, nrow=8, title=None, size=1.0):
    """[−1, 1] の画像 (B, C, H, W) を格子状に並べて表示する。"""
    grid = make_grid((imgs.detach().float().cpu() + 1) / 2, nrow=nrow, padding=1).clamp(0, 1)
    rows = (len(imgs) + nrow - 1) // nrow
    plt.figure(figsize=(nrow * size, rows * size + 0.4))
    plt.imshow(grid.permute(1, 2, 0)); plt.axis("off")
    if title:
        plt.title(title)
    plt.show()


def batched(fn, n, batch=500):
    """fn(b) を何回か呼んで n 個ぶんの結果を連結する（生成を小分けにして GPU メモリを抑える）。"""
    outs, done = [], 0
    while done < n:
        b = min(batch, n - done)
        outs.append(fn(b).cpu())
        done += b
    return torch.cat(outs)


def ts_generation_report(real, fake, tag=None, title="生成"):
    """時系列の生成の指標（PSD距離・識別スコア・山の高さの比）を計算し、図と一緒に表示する。

    real, fake: 元の単位の脈波 (N, 256)。tag を渡すと metrics.json に ts_{tag}_* として記録する。
    """
    from scipy.signal import welch
    from src.rppg_eval import FS, discriminative_score, estimate_hr, peak_height_ratio, psd_distance
    from src.utils import save_metric

    out = {"psd": psd_distance(real, fake), "disc": discriminative_score(real, fake),
           "ratio": float(np.nanmean([peak_height_ratio(x) for x in fake[:300]]))}
    ratio_real = float(np.nanmean([peak_height_ratio(x) for x in real[:300]]))
    print(f"{title}: PSD距離 {out['psd']:.3f} / 識別スコア {out['disc']:.3f} / 山の高さの比 {out['ratio']:.3f}（本物 {ratio_real:.3f}）")
    if tag:
        for k, v in out.items():
            save_metric(f"ts_{tag}_{k}", v)
    fig, ax = plt.subplots(1, 3, figsize=(17, 3.2))
    ax[0].hist([estimate_hr(x) for x in real], bins=30, alpha=0.5, label="本物")
    ax[0].hist([estimate_hr(x) for x in fake], bins=30, alpha=0.5, label="生成")
    ax[0].set_xlabel("心拍数 [bpm]"); ax[0].legend(); ax[0].set_title("心拍数分布")
    f, pr = welch(real, fs=FS, nperseg=128, axis=-1)
    _, pf = welch(fake, fs=FS, nperseg=128, axis=-1)
    ax[1].semilogy(f, pr.mean(0), label="本物"); ax[1].semilogy(f, pf.mean(0), label="生成")
    ax[1].set_xlabel("周波数 [Hz]"); ax[1].legend(); ax[1].set_title("平均パワースペクトル")
    for i in range(3):
        ax[2].plot(np.arange(256) / FS, fake[i] + 1.8 * i, color="crimson", lw=0.9)
    ax[2].set_title(f"{title}の脈波（3本）"); ax[2].set_yticks([]); ax[2].set_xlabel("秒")
    plt.tight_layout(); plt.show()
    return out


# ================================================================ 第6〜7章（潜在空間の拡散）で共通の道具
import torch.nn as nn


class CifarCNN(nn.Module):
    """クラス一致率の判定に使う CIFAR-10 の小さな分類器（精度 85% 前後）。画素値は [−1, 1]。"""

    def __init__(self):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.net = nn.Sequential(blk(3, 64), blk(64, 128), blk(128, 256), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                 nn.Dropout(0.3), nn.Linear(256, 10))

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def class_match_rate(classifier, imgs, labels, batch=500):
    """生成画像 imgs（[−1, 1]）を分類器にかけ、指定したクラス labels と一致した割合を返す。"""
    classifier.eval()
    dev = next(classifier.parameters()).device
    pred = torch.cat([classifier(imgs[i:i + batch].to(dev)).argmax(1).cpu() for i in range(0, len(imgs), batch)])
    return (pred == labels.cpu()).float().mean().item()


def cfg_model(model, y, w, null_id, convert=None):
    """クラス条件付きモデルを CFG で包み、サンプラーに渡せる fn(x, t) を返す。

    条件なし（空クラス）と条件付きを1回のバッチでまとめて計算し、ε̃ = ε_u + w(ε_c − ε_u) で合成する。
    convert(x, out, t) を渡すと合成後の出力を変換する（v-prediction → ε など）。
    """
    from src.diffusion import cfg_combine

    def fn(x, t):
        y2 = torch.cat([torch.full_like(y, null_id), y])
        out = model(torch.cat([x, x]), torch.cat([t, t]), y2).float()
        u, c = out.chunk(2)
        o = cfg_combine(u, c, w)
        return convert(x, o, t) if convert is not None else o
    return fn
