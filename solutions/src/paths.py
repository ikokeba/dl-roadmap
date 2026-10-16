"""解答用のパス設定。

データセット（data/）は本体と共有し、チェックポイント・図・ログは solutions/ の下に分けて保存する。
こうすると、解答を実行しても学習者自身の checkpoints/ や outputs/ を上書きしない。
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # リポジトリ直下（solutions/src から2つ上）
SOL_DIR = ROOT / "solutions"
DATA_DIR = ROOT / "data"                            # データセットは本体と共有
CKPT_DIR = SOL_DIR / "checkpoints"                  # 解答の学習済みの重み
OUT_DIR = SOL_DIR / "outputs"                       # 解答の図・GIF・評価値
RUNS_DIR = SOL_DIR / "runs"                         # 解答の TensorBoard ログ
