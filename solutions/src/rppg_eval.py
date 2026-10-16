"""時系列トラックの共通評価関数（復元・生成系の Phase はすべてこの関数で評価する）。

このファイルは最初から完成しています。ロードマップ本文の評価関数に、
基準線の帯域通過フィルタ・識別スコア・山の高さの比を加えています。
入力はすべて「元の単位に戻した」NumPy 配列です（torch.Tensor なら .cpu().numpy() で変換）。
"""

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt, find_peaks, welch

FS = 32


# ---------------------------------------------------------------- ロードマップ本文の評価関数
def estimate_hr(x, nfft=2048):
    """脈波 (L,) のスペクトルの山から心拍数 [bpm] を推定（0.7〜3.0 Hz の範囲）"""
    x = (x - x.mean()) * np.hanning(len(x))
    f = np.fft.rfftfreq(nfft, 1 / FS)
    p = np.abs(np.fft.rfft(x, nfft)) ** 2
    band = (f >= 0.7) & (f <= 3.0)
    return float(60 * f[band][p[band].argmax()])


def hr_mae(pred, true_hr):
    """(N, L) の脈波群から推定した心拍数と正解との平均絶対誤差 [bpm]"""
    return float(np.mean([abs(estimate_hr(p) - h) for p, h in zip(pred, true_hr)]))


def pulse_snr(x, hr, nfft=2048):
    """心拍の基本周波数と2倍音の周りの電力 ÷ それ以外の電力 [dB]（大きいほど脈波がきれい）"""
    f = np.fft.rfftfreq(nfft, 1 / FS)
    p = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), nfft)) ** 2
    f0 = hr / 60
    sig = (np.abs(f - f0) < 0.1) | (np.abs(f - 2 * f0) < 0.2)
    band = (f >= 0.5) & (f <= 4.0)
    return float(10 * np.log10(p[sig & band].sum() / p[~sig & band].sum()))


def waveform_corr(pred, clean):
    """復元波形と正解波形の相関係数の平均（1 に近いほど形が一致）"""
    return float(np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(pred, clean)]))


def psd_distance(real, fake, band=None):
    """生成用：平均対数パワースペクトルの差（小さいほど良い）

    band=(下限, 上限) [Hz] を渡すと、その帯域だけで比べる。実データ PPG-DaLiA では band=(0.5, 4.0) を使うこと。
    PPG-DaLiA は 64 → 32 Hz の間引き（decimate）で約 10 Hz 以上がほぼ 0 になっているため、
    全帯域で比べると生成側のわずかな高周波の雑音で距離が非常に大きくなる（脈波の形と関係なく 5〜8 になる）。
    """
    f, a = welch(real, fs=FS, nperseg=128, axis=-1)
    _, b = welch(fake, fs=FS, nperseg=128, axis=-1)
    m = np.ones_like(f, dtype=bool) if band is None else (f >= band[0]) & (f <= band[1])
    return float(np.sqrt(((np.log(a.mean(0)[m] + 1e-12) - np.log(b.mean(0)[m] + 1e-12)) ** 2).mean()))


# ---------------------------------------------------------------- 基準線：帯域通過フィルタ
def bandpass(x, lo=0.7, hi=3.0, fs=FS, order=3):
    """心拍の帯域（0.7〜3.0 Hz）だけを通す。x は (L,) でも (N, L) でもよい（最後の軸に沿ってかける）。"""
    b, a = butter(order, [lo, hi], btype="band", fs=fs)
    return filtfilt(b, a, x, axis=-1)


def restoration_metrics(pred, clean, true_hr) -> dict:
    """復元の3指標（心拍MAE・波形相関・脈波SNR）をまとめて計算する。

    pred, clean: (N, L)、true_hr: (N,)。clean が無い実データでは clean=None を渡す（波形相関は省略）。
    """
    pred = np.asarray(pred)
    out = {"hr_mae": hr_mae(pred, true_hr),
           "snr_db": float(np.mean([pulse_snr(p, h) for p, h in zip(pred, true_hr)]))}
    if clean is not None:
        out["corr"] = waveform_corr(pred, np.asarray(clean))
    return out


# ---------------------------------------------------------------- 生成の評価：山の高さの比
def peak_height_ratio(x, fs=FS):
    """1拍ごとの「拡張期の山の高さ ÷ 収縮期の山の高さ」の平均（重複切痕が再現できているかの目安）。

    収縮期の山を find_peaks で見つけ、次の山までの区間の最小値を基準に高さを測る。
    拡張期の山は、収縮期の山から拍の長さの 15〜45% 後ろの区間の最大値とする。
    拍が1つも取れないときは nan を返す。正解の脈波（rppg_v1 の Y）ではおよそ 0.4〜0.5 になる。
    """
    x = np.asarray(x, dtype=float)
    hr = estimate_hr(x)
    period = int(round(fs * 60 / hr))
    peaks, _ = find_peaks(x, distance=max(1, int(period * 0.7)))
    ratios = []
    for p0, p1 in zip(peaks[:-1], peaks[1:]):
        seg = x[p0:p1]
        base = seg.min()
        sys_h = x[p0] - base
        a, b = p0 + int(0.15 * (p1 - p0)), p0 + int(0.45 * (p1 - p0)) + 1
        if sys_h <= 0 or b <= a:
            continue
        ratios.append((x[a:b].max() - base) / sys_h)
    return float(np.mean(ratios)) if ratios else float("nan")


# ---------------------------------------------------------------- 生成の評価：識別スコア
class _SmallCNN1d(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 16, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 32, 7, padding=3), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
            nn.Flatten(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def discriminative_score(real, fake, epochs=20, seed=0, device=None) -> float:
    """本物と生成を見分ける小さな 1D CNN のテスト正解率から 0.5 を引いた絶対値（0 に近いほど良い）。

    real, fake: (N, L) または (N, C, L)。それぞれ 80% で学習し、残り 20% で正解率を測る。
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)

    def prep(a):
        a = torch.as_tensor(np.asarray(a), dtype=torch.float32)
        return a[:, None] if a.dim() == 2 else a

    real, fake = prep(real), prep(fake)
    n = min(len(real), len(fake))
    real, fake = real[torch.randperm(len(real), generator=g)[:n]], fake[torch.randperm(len(fake), generator=g)[:n]]
    mean, std = real.mean(), real.std()
    x = (torch.cat([real, fake]) - mean) / std
    y = torch.cat([torch.ones(n), torch.zeros(n)])
    perm = torch.randperm(2 * n, generator=g)
    x, y = x[perm], y[perm]
    n_tr = int(0.8 * len(x))
    model = _SmallCNN1d(x.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        model.train()
        for i in range(0, n_tr, 128):
            xb, yb = x[i:i + 128].to(device), y[i:i + 128].to(device)
            loss = nn.functional.binary_cross_entropy_with_logits(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        pred = (model(x[n_tr:].to(device)) > 0).float().cpu()
    acc = (pred == y[n_tr:]).float().mean().item()
    return abs(acc - 0.5)
