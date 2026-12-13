"""Agreement statistics (paper Sec. 2.6).

* Differences in percent of the mean of the two compared values.
* 95 % limits of agreement for repeated images per infant
  (Bland & Altman 2007, true value varies).
* ICC(2,1) (Shrout & Fleiss 1979).
* Confidence intervals and two-sided p-values from a cluster bootstrap
  over infants (2000 resamples).
"""

from typing import Callable, List

import numpy as np
import pandas as pd
from scipy import stats


N_BOOT = 2000


# ============================================================
# Basic measures
# ============================================================

def percent_diff(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(y - x) relative to the mean of both, in %."""

    return 100 * (y - x) / ((x + y) / 2)


def icc(values: np.ndarray) -> dict:
    """
    ICC(2,1) (two-way random, absolute agreement, single measurement) and
    ICC(3,1) (consistency) from an (n subjects, k raters) matrix.
    """

    n, k = values.shape

    grand = values.mean()
    row_means = values.mean(axis=1)
    col_means = values.mean(axis=0)

    ms_rows = k * ((row_means - grand) ** 2).sum() / (n - 1)
    ms_cols = n * ((col_means - grand) ** 2).sum() / (k - 1)

    residual = values - row_means[:, None] - col_means[None, :] + grand
    ms_error = (residual ** 2).sum() / ((n - 1) * (k - 1))

    icc_2_1 = (ms_rows - ms_error) / (ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n)
    icc_3_1 = (ms_rows - ms_error) / (ms_rows + (k - 1) * ms_error)

    return {"icc_2_1": float(icc_2_1), "icc_3_1": float(icc_3_1)}


def lins_ccc(x: np.ndarray, y: np.ndarray) -> float:

    cov = np.mean((x - x.mean()) * (y - y.mean()))

    return float(2 * cov / (x.var() + y.var() + (x.mean() - y.mean()) ** 2))


def loa_repeated(diff: np.ndarray, subject: np.ndarray) -> dict:
    """
    Limits of agreement with several observations per subject
    (Bland & Altman 2007, 'true value varies', unequal numbers of
    observations): var(d) = between-subject + within-subject variance from
    a one-way ANOVA of the differences.
    """

    df = pd.DataFrame({"d": diff, "p": subject})
    groups = df.groupby("p")["d"]

    n_total = len(df)
    k = groups.ngroups
    m = groups.size().to_numpy()

    grand = df["d"].mean()

    ss_within = ((df["d"] - groups.transform("mean")) ** 2).sum()
    ss_between = (m * (groups.mean().to_numpy() - grand) ** 2).sum()

    ms_within = ss_within / (n_total - k)
    ms_between = ss_between / (k - 1)

    n0 = (n_total ** 2 - (m ** 2).sum()) / ((k - 1) * n_total)

    var_between = max((ms_between - ms_within) / n0, 0.0)
    sd = np.sqrt(var_between + ms_within)

    return {
        "bias": grand, "sd": sd, "loa_lower": grand - 1.96 * sd, "loa_upper": grand + 1.96 * sd,
        "sd_between": np.sqrt(var_between), "sd_within": np.sqrt(ms_within),
    }


# ============================================================
# Cluster bootstrap over infants
# ============================================================

def cluster_samples(subject: pd.Series, n_boot: int = N_BOOT, seed: int = 0) -> List[np.ndarray]:
    """
    n_boot resamples of row positions: infants are drawn with replacement
    and contribute all their images. `subject` must have a 0..n-1 index.
    """

    groups = [g.index.to_numpy() for _, g in subject.groupby(subject)]
    rng = np.random.default_rng(seed)

    return [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(n_boot)]


def boot(values: np.ndarray, statistic: Callable, samples) -> tuple:
    """(2.5th percentile, 97.5th percentile, all bootstrap values)."""

    b = np.array([statistic(values[i]) for i in samples])

    return np.percentile(b, 2.5), np.percentile(b, 97.5), b


def boot_p(b: np.ndarray) -> float:
    """Two-sided bootstrap p-value for H0: statistic = 0."""

    return float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())))


def fmt_p(p: float) -> str:

    return "<0.001" if p < 0.001 else f"{p:.3f}"


# ============================================================
# Comparisons
# ============================================================

def agreement(d: pd.DataFrame, ref: str, test: str, samples, subject: str = "infant") -> dict:
    """Agreement of column `test` against column `ref`."""

    x, y = d[ref].to_numpy(float), d[test].to_numpy(float)
    pct = percent_diff(x, y)
    xy = np.column_stack([x, y])

    loa = loa_repeated(pct, d[subject].to_numpy())
    loa_mm = loa_repeated(y - x, d[subject].to_numpy())

    bias_lo, bias_hi, bias_b = boot(pct, np.mean, samples)
    icc_lo, icc_hi, _ = boot(xy, lambda v: icc(v)["icc_2_1"], samples)
    ccc_lo, ccc_hi, _ = boot(xy, lambda v: lins_ccc(v[:, 0], v[:, 1]), samples)
    mad_lo, mad_hi, _ = boot(np.abs(pct), np.mean, samples)

    return {
        "reference": ref, "test": test, "n_images": len(x), "n_infants": d[subject].nunique(),
        "bias_percent": pct.mean(), "bias_ci_low": bias_lo, "bias_ci_high": bias_hi, "bias_p_cluster": boot_p(bias_b),
        "loa_lower_percent": loa["loa_lower"], "loa_upper_percent": loa["loa_upper"],
        "loa_lower_percent_image_level": pct.mean() - 1.96 * pct.std(ddof=1),
        "loa_upper_percent_image_level": pct.mean() + 1.96 * pct.std(ddof=1),
        "bias_mm": (y - x).mean(), "loa_lower_mm": loa_mm["loa_lower"], "loa_upper_mm": loa_mm["loa_upper"],
        "mean_abs_diff_percent": np.abs(pct).mean(), "mad_ci_low": mad_lo, "mad_ci_high": mad_hi,
        "mae_mm": np.abs(y - x).mean(),
        "icc_2_1": icc(xy)["icc_2_1"], "icc_ci_low": icc_lo, "icc_ci_high": icc_hi,
        "lins_ccc": lins_ccc(x, y), "ccc_ci_low": ccc_lo, "ccc_ci_high": ccc_hi,
        "pearson_r": stats.pearsonr(x, y)[0],
        "within_10pct_percent_descriptive": 100 * (np.abs(pct) <= 10).mean(),
    }


def compare_abs(d: pd.DataFrame, samples, ref: str, a: str, b: str) -> dict:
    """|a - ref| vs |b - ref| in % of the mean (paired, cluster bootstrap)."""

    r = d[ref].to_numpy(float)
    ea = np.abs(percent_diff(r, d[a].to_numpy(float)))
    eb = np.abs(percent_diff(r, d[b].to_numpy(float)))

    lo, hi, bb = boot(ea - eb, np.mean, samples)

    return {
        "reference": ref, "a": a, "b": b,
        "mean_abs_diff_a_percent": ea.mean(), "mean_abs_diff_b_percent": eb.mean(),
        "difference_a_minus_b": (ea - eb).mean(), "difference_ci_low": lo, "difference_ci_high": hi,
        "a_closer_percent_of_images": 100 * (ea < eb).mean(),
        "p_cluster_bootstrap": boot_p(bb), "p_wilcoxon_images": stats.wilcoxon(ea, eb).pvalue,
    }
