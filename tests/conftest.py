"""全テスト共通の設定。

1. どのテストも同じ乱数で始める（torch.manual_seed(0)）。
2. GPU が無い環境では @pytest.mark.gpu の付いたテストを SKIP する。
3. 未実装（NotImplementedError）のテストの扱い:
   - `uv run pytest tests/test_phase06.py -v` のようにファイルを指定して実行したとき
       → ロードマップどおり FAILED になる（テスト自体が動いている証拠）
   - `uv run pytest` や `uv run pytest -m "not slow"` で全体を実行したとき
       → まだ着手していない Phase として SKIPPED（未実装）と表示する
     これにより、全体実行では「過去の Phase を壊していないか」だけを確認できる。
"""

import os
import sys
from pathlib import Path

import pytest
import torch

# 環境変数 DL_ROADMAP_SOLUTIONS=1 のときは、解答（solutions/src）に対してテストを実行する
#   PowerShell: $env:DL_ROADMAP_SOLUTIONS = "1"; uv run pytest; Remove-Item Env:DL_ROADMAP_SOLUTIONS
if os.environ.get("DL_ROADMAP_SOLUTIONS") == "1":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solutions"))


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)  # どのテストも同じ乱数で始める


def pytest_collection_modifyitems(config, items):
    if not torch.cuda.is_available():
        skip = pytest.mark.skip(reason="GPUなし")
        for item in items:
            if "gpu" in item.keywords:
                item.add_marker(skip)


def _explicitly_selected(item) -> bool:
    """コマンドラインでこのテストファイル（またはテスト）を直接指定したか。"""
    test_file = Path(str(item.fspath)).resolve()
    for arg in item.config.args:
        target = Path(arg.split("::")[0])
        if not target.is_absolute():
            target = Path(item.config.invocation_params.dir) / target
        if target.resolve() == test_file:
            return True
    return False


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if (rep.failed and call.excinfo is not None
            and call.excinfo.errisinstance(NotImplementedError)
            and not _explicitly_selected(item)):
        rep.outcome = "skipped"
        rep.longrepr = (str(item.fspath), item.location[1] or 0, "未実装（このPhaseはまだ未着手）")
