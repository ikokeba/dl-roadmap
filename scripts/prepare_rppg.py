"""合成データ rppg_v1 を生成して data/rppg/rppg_v1.pt に保存する（時系列トラック）。

    uv run python scripts/prepare_rppg.py

シード0で一度だけ生成し、以後は作り直さない（既にあれば何もしない）。
Phase 1 のノートブックからも同じ処理（build_rppg_v1）を呼べます。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src を読み込めるようにする

from src.rppg_data import build_rppg_v1

if __name__ == "__main__":
    build_rppg_v1()
