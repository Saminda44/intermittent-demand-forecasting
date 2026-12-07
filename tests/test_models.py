import numpy as np
import pytest

from idf import stats_models as sm
from idf.classify import adi_cv2, classify
from idf.metrics import bias_pct, mase, rmsse, wape


def test_classification_quadrants():
    assert classify(np.array([5, 6, 5, 6, 5, 6, 5, 6.0])) == "smooth"
    assert classify(np.array([1, 20, 1, 30, 2, 25, 1, 40.0])) == "erratic"
    assert classify(np.array([0, 0, 5, 0, 0, 6, 0, 5.0])) == "intermittent"
    assert classify(np.array([0, 0, 1, 0, 0, 40, 0, 3.0])) == "lumpy"
    assert classify(np.zeros(8)) == "no_demand"


def test_adi_definition():
    adi, cv2 = adi_cv2(np.array([0, 4, 0, 4.0]))
    assert adi == 2.0 and cv2 == 0.0


def test_croston_on_regular_intermittent_series():
    # demand of 6 every 3rd period: true rate 2 per period
    y = np.array([0, 0, 6] * 20, dtype=float)
    assert sm.croston(0.1)(y, 1)[0] == pytest.approx(2.0, rel=1e-6)
    assert sm.sba(0.1)(y, 1)[0] == pytest.approx(2.0 * 0.95, rel=1e-6)


def test_tsb_decays_after_obsolescence_but_croston_does_not():
    y = np.array([5.0] * 24 + [0.0] * 24)
    assert sm.tsb()(y, 1)[0] < 0.5
    assert sm.croston()(y, 1)[0] == pytest.approx(5.0)


def test_seasonal_naive_repeats_last_year():
    y = np.arange(24, dtype=float)
    np.testing.assert_array_equal(sm.seasonal_naive(y, 3), [12, 13, 14])


def test_damped_holt_never_negative():
    y = np.array([10, 8, 6, 4, 2, 1, 0.0])
    assert (sm.damped_holt()(y, 6) >= 0).all()


def test_all_local_models_return_horizon():
    y = np.random.default_rng(0).poisson(2, 36).astype(float)
    for name, f in sm.LOCAL_MODELS.items():
        out = f(y, 3)
        assert out.shape == (3,), name
        assert np.isfinite(out).all(), name


def test_metrics():
    hist = np.array([1.0, 3.0, 1.0, 3.0])  # naive MAE scale 2, MSE scale 4
    a, f = np.array([2.0, 2.0]), np.array([4.0, 0.0])
    assert mase(a, f, hist) == 1.0
    assert rmsse(a, f, hist) == 1.0
    assert bias_pct(10, 12) == 20.0
    assert wape(a, f) == 100.0
