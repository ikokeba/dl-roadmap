"""実データ PPG-DaLiA の読み込みと窓分割（Phase 17 以降・最終課題）。

このファイルは最初から完成しています。データの準備は次のスクリプトで行います。

    uv run python scripts/prepare_dalia.py

出典: PPG-DaLiA（Reiss et al., 2019）、UCI Machine Learning Repository #495、CC BY 4.0
成果物や資料に使うときは、データセット名・作成者・ライセンスを明記すること。
"""

import pickle
import zipfile
from pathlib import Path

import numpy as np
import torch
from scipy.signal import decimate

from src.paths import DATA_DIR

DALIA_DIR = DATA_DIR / "dalia"
DALIA_RAW_DIR = DALIA_DIR / "PPG_FieldStudy"          # 自分で展開した場合の被験者フォルダ（S1〜S15）の置き場
DALIA_DATA_ZIP = DALIA_DIR / "data.zip"               # scripts/prepare_dalia.py が置く zip
DALIA_V1_PATH = DALIA_DIR / "dalia_v1.pt"

# 被験者単位で分割する（同じ人の窓が訓練とテストの両方に入らないようにする）
SPLITS = {
    "train": [f"S{i}" for i in range(1, 11)],
    "val": ["S11", "S12"],
    "test": ["S13", "S14", "S15"],
}

# 活動ラベル（readme.pdf の定義。0 は活動の切り替え中）
ACTIVITY_NAMES = {0: "切り替え中", 1: "座位", 2: "階段", 3: "テーブルサッカー", 4: "自転車",
                  5: "運転", 6: "昼食", 7: "歩行", 8: "デスクワーク"}


def load_subject(path):
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="latin1")   # Python 2 時代の pickle のため
    bvp = decimate(d["signal"]["wrist"]["BVP"][:, 0], 2)    # 64 → 32 Hz
    acc = d["signal"]["wrist"]["ACC"]                       # 32 Hz, (T, 3)
    mag = np.linalg.norm(acc, axis=1); mag -= mag.mean()      # 動きの大きさ
    hr = d["label"]                                           # 8秒窓ごとの心拍数
    return bvp, mag, hr, d["activity"][:, 0]


def windows(bvp, mag, hr, act, L=256, step=64):
    xs, hrs, acts = [], [], []
    for i, h in enumerate(hr):                 # 窓 i は 2秒（64点）ずつずれる
        s = i * step
        if s + L > min(len(bvp), len(mag)):
            break
        xs.append(np.stack([bvp[s:s + L], mag[s:s + L]]))
        hrs.append(h); acts.append(act[int((s + L / 2) / 32 * 4)])   # 活動ラベルは 4 Hz
    return np.array(xs, np.float32), np.array(hrs, np.float32), np.array(acts)


def _subject_pkls(source: Path, workdir: Path):
    """S1〜S15 の pkl のパスを順に返す。source が data.zip なら1人分ずつ展開し、使い終わったら消す。"""
    if source.suffix == ".zip":
        with zipfile.ZipFile(source) as zf:
            for i in range(1, 16):
                member = f"PPG_FieldStudy/S{i}/S{i}.pkl"
                pkl = Path(zf.extract(member, workdir))     # 1人分で 1〜2GB
                try:
                    yield i, pkl
                finally:
                    pkl.unlink()
                    pkl.parent.rmdir()                       # 空になった S{i} フォルダも消す
        (workdir / "PPG_FieldStudy").rmdir()
    else:
        for i in range(1, 16):
            pkl = source / f"S{i}" / f"S{i}.pkl"
            if not pkl.exists():
                raise FileNotFoundError(f"{pkl} がありません。")
            yield i, pkl


def build_dalia_v1(source=DALIA_RAW_DIR, path=DALIA_V1_PATH, overwrite=False) -> Path:
    """全被験者を窓に切り出して1つのファイルに保存する。既にあれば作り直さない。

    source: 展開済みの PPG_FieldStudy フォルダ、または data.zip（全部を展開すると約24GBになるため、
            zip を渡すと1人分ずつ展開して処理する）
    保存する辞書:
        X (N, 2, 256): ch0 = 手首の脈波 BVP（32 Hz）、ch1 = 加速度の大きさ（平均を引いたもの）
        hr (N,): 心電図由来の心拍数 [bpm]、act (N,): 活動ラベル、subject (N,): 被験者番号（1〜15）
        splits: SPLITS と同じ被験者の分け方
    """
    source, path = Path(source), Path(path)
    if path.exists() and not overwrite:
        print(f"既に存在するので作り直しません: {path}")
        return path
    xs, hrs, acts, subs = [], [], [], []
    for i, pkl in _subject_pkls(source, path.parent):
        x, h, a = windows(*load_subject(pkl))
        xs.append(x); hrs.append(h); acts.append(a); subs.append(np.full(len(x), i))
        print(f"S{i}: {len(x)} 窓", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"X": torch.tensor(np.concatenate(xs)), "hr": torch.tensor(np.concatenate(hrs)),
                "act": torch.tensor(np.concatenate(acts)).long(),
                "subject": torch.tensor(np.concatenate(subs)).long(), "splits": SPLITS}, path)
    print(f"保存しました: {path}")
    return path


def load_dalia_v1(path=DALIA_V1_PATH) -> dict:
    """保存済みの dalia_v1 を読み込む。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} がありません。先に uv run python scripts/prepare_dalia.py を実行してください。")
    return torch.load(path)


def select(d: dict, split: str) -> dict:
    """dalia_v1 から "train" / "val" / "test" の被験者の窓だけを取り出す。"""
    ids = [int(s[1:]) for s in d["splits"][split]]
    m = torch.isin(d["subject"], torch.tensor(ids))
    return {k: d[k][m] for k in ("X", "hr", "act", "subject")}
