"""実データ PPG-DaLiA を準備して data/dalia/dalia_v1.pt を作る（Phase 17 の前に1回だけ実行）。

    uv run python scripts/prepare_dalia.py                  # ダウンロードから窓分割まで全自動（30分前後）
    uv run python scripts/prepare_dalia.py --zip D:\\ppg+dalia.zip   # ブラウザで取得済みの zip を使う

処理の流れ:
    1. UCI から ppg+dalia.zip（約2.7GB）をダウンロードする
    2. 中の data.zip（約2.9GB）と readme.pdf を data/dalia/ に取り出す
    3. data.zip から被験者1人分の pkl（1〜2GB）ずつ展開 → 窓に切り出す → pkl を消す、を15人分くり返す
       （全部を一度に展開すると約24GBになるため）
    4. data/dalia/dalia_v1.pt（約130MB）に保存する

必要な空き容量は作業中に最大 8GB ほどです。完成後に --cleanup を付けて実行すると data.zip を消せます。
データの中身（キー名・ラベルの並び）は data/dalia/readme.pdf で確認できます。

出典: PPG-DaLiA（Reiss et al., 2019）、UCI Machine Learning Repository #495、CC BY 4.0
"""

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src を読み込めるようにする

from tqdm import tqdm

from src.dalia_data import DALIA_DATA_ZIP, DALIA_DIR, DALIA_V1_PATH, build_dalia_v1

URL = "https://archive.ics.uci.edu/static/public/495/ppg+dalia.zip"


def download(url: str, dest: Path) -> None:
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0)) or None
        with tqdm(total=total, unit="B", unit_scale=True, desc="ダウンロード") as bar:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.replace(dest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, help="取得済みの ppg+dalia.zip のパス（省略するとダウンロードする）")
    parser.add_argument("--cleanup", action="store_true", help="dalia_v1.pt の作成後に data.zip を削除する")
    args = parser.parse_args()
    DALIA_DIR.mkdir(parents=True, exist_ok=True)

    if not DALIA_V1_PATH.exists():
        if not DALIA_DATA_ZIP.exists():
            outer = args.zip or DALIA_DIR / "ppg_dalia.zip"
            if not outer.exists():
                print(f"{URL} をダウンロードします（約2.7GB）")
                download(URL, outer)
            print("data.zip と readme.pdf を取り出しています…")
            with zipfile.ZipFile(outer) as zf:
                for name in ("data.zip", "readme.pdf"):
                    with zf.open(name) as src, open(DALIA_DIR / name, "wb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)
            if args.zip is None:
                outer.unlink()      # 自分でダウンロードしたものは消して容量を空ける
        print("被験者ごとに窓へ切り出しています（1人あたり1〜2分）…")
        build_dalia_v1(DALIA_DATA_ZIP)
    else:
        print(f"既に存在します: {DALIA_V1_PATH}")

    if args.cleanup and DALIA_DATA_ZIP.exists():
        DALIA_DATA_ZIP.unlink()
        print("data.zip を削除しました")
    print("完了。uv run pytest tests/test_dalia_data.py -v で確認できます。")


if __name__ == "__main__":
    main()
