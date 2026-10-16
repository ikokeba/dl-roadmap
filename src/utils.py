"""共通の道具：シード固定・デバイス選択・チェックポイント・計測・EMA・評価値の記録。

このファイルは最初から完成しています（ロードマップ第0章・共通基盤B のコード）。
"""

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.paths import OUT_DIR

METRICS_PATH = OUT_DIR / "metrics.json"


# ---------------------------------------------------------------- 再現性・デバイス
def seed_everything(seed: int = 42) -> None:
    """Python・NumPy・PyTorch の乱数をまとめて固定する。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """GPU が使えれば cuda、なければ cpu を返す。"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    """パラメータ数を数える。trainable_only=True なら学習対象（requires_grad）だけ。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


# ---------------------------------------------------------------- チェックポイント
def save_ckpt(path, step: int, model: nn.Module, ema: nn.Module | None = None,
              opt: torch.optim.Optimizer | None = None) -> None:
    """一時ファイルに書いてから置き換えるので、保存中に止まっても前回分が壊れない。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {"step": step, "model": model.state_dict()}
    if ema is not None:
        state["ema"] = ema.state_dict()
    if opt is not None:
        state["opt"] = opt.state_dict()
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_ckpt(path, model: nn.Module, ema: nn.Module | None = None,
              opt: torch.optim.Optimizer | None = None, device="cpu") -> int:
    """save_ckpt で保存した内容を読み込み、保存時のステップ数を返す（この次から再開する）。"""
    ck = torch.load(path, map_location=device)
    model.load_state_dict(ck["model"])
    if ema is not None and "ema" in ck:
        ema.load_state_dict(ck["ema"])
    if opt is not None and "opt" in ck:
        opt.load_state_dict(ck["opt"])
    return ck["step"]


# ---------------------------------------------------------------- EMA（Phase 12 以降）
@torch.no_grad()
def update_ema(ema: nn.Module, model: nn.Module, decay: float = 0.999) -> None:
    """ema の重みを model の重みの指数移動平均で更新する。ema は copy.deepcopy(model).eval() で作る。"""
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.mul_(decay).add_(p.detach(), alpha=1 - decay)
    for be, b in zip(ema.buffers(), model.buffers()):
        be.copy_(b)


# ---------------------------------------------------------------- 計測（共通基盤B）
def measure(step_fn, n: int = 50) -> tuple[float, float]:
    """1ステップの平均時間 [秒] とピーク VRAM [GB] を測る。学習を始める前に必ず実行する。

    step_fn: 引数なしで1ステップ分（順伝播・逆伝播・更新）を実行する関数
    """
    cuda = torch.cuda.is_available()
    step_fn()                                   # 初回は準備処理が入るので除外
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(n):
        step_fn()
    if cuda:
        torch.cuda.synchronize()
    sec = (time.perf_counter() - t0) / n
    gb = torch.cuda.max_memory_allocated() / 2**30 if cuda else float("nan")
    print(f"{sec * 1000:.1f} ms/step, peak {gb:.2f} GB")
    return sec, gb


# ---------------------------------------------------------------- 図の日本語表示
def setup_matplotlib_japanese() -> str | None:
    """matplotlib のグラフで日本語が文字化け（□）しないよう、使える日本語フォントを設定する。

    Windows の Yu Gothic / Meiryo、Mac の Hiragino、Linux の Noto Sans CJK の順に探す。
    設定したフォント名を返す（見つからなければ None）。
    """
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Yu Gothic", "Meiryo", "MS Gothic", "Hiragino Sans", "Noto Sans CJK JP", "IPAexGothic"):
        if name in available:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False   # マイナス記号の文字化けを防ぐ
            return name
    return None


# ---------------------------------------------------------------- 評価値の記録
def save_metric(name: str, value: float) -> None:
    """評価値を outputs/metrics.json に保存する（slow テストがここを読んで合否を判定する）。

    例: save_metric("phase12_fid", 18.3)
    """
    metrics = load_metrics()
    metrics[name] = float(value)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")


def load_metrics() -> dict:
    """outputs/metrics.json を読む。まだ無ければ空の辞書。"""
    if not METRICS_PATH.exists():
        return {}
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
