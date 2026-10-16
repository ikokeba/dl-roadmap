"""リポジトリ内の主要フォルダのパス。

ノートブック（notebooks/）・スクリプト（scripts/）・テスト（tests/）のどこから実行しても
同じ場所を指すように、このファイルの位置を基準にしています。
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"                # データセット（自動ダウンロード・生成）
CKPT_DIR = ROOT / "checkpoints"         # 学習済みの重み
OUT_DIR = ROOT / "outputs"              # 図・GIF・評価値
RUNS_DIR = ROOT / "runs"                # TensorBoard ログ
