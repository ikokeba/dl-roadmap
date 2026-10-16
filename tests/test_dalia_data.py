"""実データ PPG-DaLiA（src/dalia_data.py）

data/dalia/dalia_v1.pt が無いときは SKIP する（準備は uv run python scripts/prepare_dalia.py）。
"""

import numpy as np
import pytest
import torch

from src.dalia_data import DALIA_V1_PATH, load_dalia_v1, select
from src.rppg_eval import bandpass, estimate_hr

pytestmark = pytest.mark.skipif(not DALIA_V1_PATH.exists(), reason="dalia_v1.pt が未作成（scripts/prepare_dalia.py）")


@pytest.fixture(scope="module")
def d():
    return load_dalia_v1()


def test_windows_and_labels_match(d):
    n = len(d["X"])
    assert d["X"].shape[1:] == (2, 256)
    assert len(d["hr"]) == len(d["act"]) == len(d["subject"]) == n
    assert set(d["subject"].unique().tolist()) == set(range(1, 16))


def test_no_subject_overlap(d):
    subs = {k: set(select(d, k)["subject"].unique().tolist()) for k in ("train", "val", "test")}
    assert not (subs["train"] & subs["val"]) and not (subs["train"] & subs["test"]) and not (subs["val"] & subs["test"])
    assert sum(len(select(d, k)["X"]) for k in ("train", "val", "test")) == len(d["X"])


def test_bandpass_baseline_is_good_when_sitting(d):
    sit = d["act"] == 1                               # 座位（安静）の窓
    x, hr = d["X"][sit, 0].numpy(), d["hr"][sit].numpy()
    est = np.array([estimate_hr(a) for a in bandpass(x)])
    mae = np.mean(np.abs(est - hr))
    print(f"座位の窓 {sit.sum().item()} 個、帯域通過フィルタの心拍MAE = {mae:.2f} bpm")
    assert mae < 10
