"""時系列トラック：合成データ rppg_v1（src/rppg_data.py）と評価関数（src/rppg_eval.py）

データ生成は完成済みなので、最初から PASSED になる（環境の確認を兼ねる）。
"""

import numpy as np
import pytest
import torch

from src.rppg_data import generate_rppg_v1
from src.rppg_eval import bandpass, estimate_hr, peak_height_ratio, pulse_snr


@pytest.fixture(scope="module")
def data():
    return generate_rppg_v1()


def test_same_seed_same_data(data):
    small1, small2 = generate_rppg_v1(n_per_class=20), generate_rppg_v1(n_per_class=20)
    assert torch.equal(small1["X"], small2["X"]) and torch.equal(small1["Y"], small2["Y"])


def test_shapes_and_class_counts(data):
    assert data["X"].shape == (6000, 2, 256) and data["Y"].shape == (6000, 1, 256)
    assert torch.bincount(data["cls"]).tolist() == [2000, 2000, 2000]
    assert data["n_test"] == 1200


def test_hr_estimate_from_clean_pulse(data):
    est = np.array([estimate_hr(y) for y in data["Y"][:, 0].numpy()])
    err = np.abs(est - data["hr"].numpy())
    assert np.mean(err <= 3) >= 0.95, f"±3 bpm 以内の割合: {np.mean(err <= 3):.3f}"


def test_bandpass_baseline_runs(data):
    x = data["X"][:50, 0].numpy()
    y = bandpass(x)
    assert y.shape == x.shape
    snr = [pulse_snr(a, h) for a, h in zip(y, data["hr"][:50].numpy())]
    assert np.all(np.isfinite(snr))


def test_peak_height_ratio_of_clean_pulse(data):
    r = np.nanmean([peak_height_ratio(y) for y in data["Y"][:200, 0].numpy()])
    assert 0.3 < r < 0.7
