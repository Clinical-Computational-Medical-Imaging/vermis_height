import numpy as np
import pandas as pd
import pytest

from vermis_height.stats import boot_p, cluster_samples, icc, loa_repeated, percent_diff


def test_percent_diff():

    assert percent_diff(np.array([10.0]), np.array([11.0]))[0] == pytest.approx(100 / 10.5)


def test_icc_perfect_agreement():

    x = np.array([10.0, 12.0, 15.0, 20.0])

    assert icc(np.column_stack([x, x]))["icc_2_1"] == pytest.approx(1.0)


def test_loa_identical_repeats_reduce_to_subject_level():

    # every infant has two identical differences: no within-infant
    # variance, so the SD is the SD of the infants' differences
    rng = np.random.default_rng(1)
    per_infant = rng.normal(1.0, 2.0, 100)

    loa = loa_repeated(np.repeat(per_infant, 2), np.repeat(np.arange(100), 2))

    assert loa["sd_within"] == pytest.approx(0.0, abs=1e-12)
    assert loa["sd"] == pytest.approx(per_infant.std(ddof=1), rel=1e-9)
    assert loa["bias"] == pytest.approx(per_infant.mean())


def test_cluster_bootstrap_keeps_infants_together():

    infant = pd.Series(["a", "a", "b", "c", "c", "c"])

    for s in cluster_samples(infant, n_boot=50):
        drawn = infant.iloc[s]
        for name, count in drawn.value_counts().items():
            assert count % (infant == name).sum() == 0


def test_boot_p():

    assert boot_p(np.ones(100)) == 0.0
    assert boot_p(np.r_[np.ones(50), -np.ones(50)]) == 1.0
