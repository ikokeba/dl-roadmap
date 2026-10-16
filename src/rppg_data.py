"""合成データ rppg_v1：rPPG 脈波＋体動ノイズ（時系列トラック）。

このファイルは最初から完成しています。データ生成のコードはロードマップ本文と同一で、
シード0で生成すれば誰の環境でも同じデータになります。

    from src.rppg_data import build_rppg_v1, load_rppg_v1
    build_rppg_v1()          # 初回だけ。data/rppg/rppg_v1.pt を作る（既にあれば何もしない）
    d = load_rppg_v1()       # 以後は読み込むだけ
"""

from pathlib import Path

import numpy as np
import torch

from src.paths import DATA_DIR

FS, L = 32, 256
RPPG_V1_PATH = DATA_DIR / "rppg" / "rppg_v1.pt"
CLASS_NAMES = ["静止", "頭部の動き", "照明変化"]


def smooth(x, sigma):
    k = np.exp(-0.5 * (np.arange(-3 * sigma, 3 * sigma + 1) / sigma) ** 2)
    return np.convolve(x, k / k.sum(), mode="same")


def pulse_shape(phase):
    """1拍の形。phase は拍の中の位置（0〜1）"""
    systolic = np.exp(-((phase - 0.18) ** 2) / (2 * 0.06 ** 2))
    diastolic = 0.45 * np.exp(-((phase - 0.45) ** 2) / (2 * 0.09 ** 2))
    return systolic + diastolic


def make_sample(cls, rng):
    t = np.arange(L) / FS
    hr, rr = rng.uniform(50, 110), rng.uniform(0.15, 0.35)
    resp = np.sin(2 * np.pi * rr * t + rng.uniform(0, 2 * np.pi))
    inst_hr = hr + 3 * resp                               # 呼吸性洞性不整脈
    phase = (np.cumsum(inst_hr / 60 / FS) + rng.uniform()) % 1
    clean = pulse_shape(phase) * (1 + 0.1 * resp) + 0.15 * resp  # 振幅変調と基線の揺れ
    motion = 0.02 * rng.standard_normal(L)
    noise = 0.05 * rng.standard_normal(L)                 # センサ雑音
    if cls == 1:                                          # 頭部の動き
        sway = smooth(rng.standard_normal(L), 12) * 6
        jerks = np.zeros(L)
        jerks[rng.integers(0, L, rng.integers(1, 4))] = rng.choice([-1, 1], 3)[:1] * rng.uniform(2, 4)
        motion = sway + smooth(jerks, 2) * 4
        noise += rng.uniform(0.6, 1.2) * motion
    elif cls == 2:                                        # 照明変化
        period = rng.uniform(1.0, 3.0)
        light = (np.sin(2 * np.pi * t / period + rng.uniform(0, 2 * np.pi)) > 0.6).astype(float)
        noise += rng.uniform(0.8, 1.5) * smooth(light, 2)
    noisy = clean + noise
    x = np.stack([noisy, motion]).astype(np.float32)
    return x, clean[None].astype(np.float32), {"cls": cls, "hr": hr, "rr": rr}


def generate_rppg_v1(n_per_class=2000, seed=0) -> dict:
    """rppg_v1 をメモリ上に生成して辞書で返す（保存はしない）。"""
    rng = np.random.default_rng(seed)
    xs, ys, metas = [], [], []
    for cls in range(3):
        for _ in range(n_per_class):
            x, y, m = make_sample(cls, rng)
            xs.append(x); ys.append(y); metas.append(m)
    perm = rng.permutation(len(xs))
    X, Y = torch.tensor(np.stack(xs))[perm], torch.tensor(np.stack(ys))[perm]
    meta = {k: torch.tensor([metas[i][k] for i in perm]) for k in ("cls", "hr", "rr")}
    n_test = len(X) // 5
    return {"X": X, "Y": Y, **meta, "n_test": n_test,
            "x_mean": X[n_test:].mean(dim=(0, 2), keepdim=True), "x_std": X[n_test:].std(dim=(0, 2), keepdim=True),
            "y_mean": Y[n_test:].mean(), "y_std": Y[n_test:].std()}


def build_rppg_v1(path=RPPG_V1_PATH, n_per_class=2000, seed=0, overwrite=False) -> Path:
    """rppg_v1 を生成して保存する。比較が無意味にならないよう、既にあれば作り直さない。"""
    path = Path(path)
    if path.exists() and not overwrite:
        print(f"既に存在するので作り直しません: {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(generate_rppg_v1(n_per_class, seed), path)
    print(f"保存しました: {path}")
    return path


def load_rppg_v1(path=RPPG_V1_PATH) -> dict:
    """保存済みの rppg_v1 を読み込む。無ければ先に build_rppg_v1() を実行する。

    戻り値の主なキー:
        X (N, 2, 256): 観測信号（ch0 = 観測 rPPG、ch1 = 頭の動き）
        Y (N, 1, 256): 正解の脈波
        cls (N,) / hr (N,) / rr (N,): ノイズの種類 / 心拍数 [bpm] / 呼吸数 [Hz]
        n_test: 先頭 n_test 本がテスト、残りが訓練
        x_mean, x_std, y_mean, y_std: 訓練データだけで計算した標準化の統計量
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} がありません。先に build_rppg_v1() を実行してください。")
    return torch.load(path)


def split(d: dict) -> tuple[dict, dict]:
    """rppg_v1 の辞書を (訓練, テスト) に分ける。各辞書は X, Y, cls, hr, rr を持つ。"""
    n = d["n_test"]
    keys = ("X", "Y", "cls", "hr", "rr")
    return {k: d[k][n:] for k in keys}, {k: d[k][:n] for k in keys}


def normalize_x(X, d):
    """観測信号を標準化する: (X - x_mean) / x_std"""
    return (X - d["x_mean"]) / d["x_std"]


def normalize_y(Y, d):
    """脈波を標準化する: (Y - y_mean) / y_std"""
    return (Y - d["y_mean"]) / d["y_std"]


def denormalize_y(Yn, d):
    """標準化した脈波を元の単位に戻す（評価の前に必ず戻す）"""
    return Yn * d["y_std"] + d["y_mean"]
