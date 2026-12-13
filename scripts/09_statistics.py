#!/usr/bin/env python3
"""
All statistics of the paper (Tab. 1, Sec. 3) from per_image.csv.

Unit of measurement: the image; independent unit: the infant. Differences
in % of the mean of the two compared values; 95 % limits of agreement for
repeated images per infant (Bland & Altman 2007); ICC(2,1); CIs and
p-values from a cluster bootstrap over infants (2000 resamples, seed 0).

Comparison with the inter-observer variability, three ways:

    mean pairwise  |method - observer| averaged over the observers vs
                   |observer - observer| averaged over the observer pairs
    leave-one-out  for each observer X: |method - consensus| vs
                   |X - consensus|, consensus = mean of the other observers
    pairwise       for each observer X and other observer Y:
                   |method - X| vs |Y - X|

Outputs in --output-dir: tables/*.csv and summary.md.
"""

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vermis_height.stats import (agreement, boot, boot_p, cluster_samples, compare_abs, fmt_p, icc,  # noqa: E402
                                 percent_diff)


def load(args, labels: dict) -> pd.DataFrame:

    d = pd.read_csv(args.per_image, dtype={"sample_id": str})

    for path, col in ((args.ssm_csv, "ssm"), (args.ssm50_csv, "ssm50")):

        if path is None:
            continue

        s = pd.read_csv(path, dtype={"sample_id": str})
        s = s[s["success"].astype(str) == "True"]
        value = "vh_ssm_mm" if "vh_ssm_mm" in s.columns else "pair_fitted_mm"
        d = d.merge(s[["sample_id", value]].rename(columns={value: col}), on="sample_id", how="left")

    d["raters_mean"] = d[args.raters].mean(axis=1)

    for r in args.raters:
        d[f"consensus_without_{r}"] = d[[o for o in args.raters if o != r]].mean(axis=1)
        labels[f"consensus_without_{r}"] = f"mean of the other observers (without {labels[r]})"

    need = args.raters + [m for m in ("chord", "chord_manual_seg", "ssm", "ssm50", "parallel", "longest") if m in d] + ["infant", "pma_weeks"]
    missing = d[need].isna().any(axis=1)

    if missing.any():
        raise ValueError(f"missing values for {d.loc[missing, 'sample_id'].tolist()}")

    return d.reset_index(drop=True)


def main():

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-image", required=True, help="per_image.csv of 05_collect_measurements.py")
    ap.add_argument("--raters", nargs="+", default=["rater1", "rater2", "rater3"])
    ap.add_argument("--ssm-csv", default=None, help="07_fit_shape_model.py output (100 landmarks, 15-60)")
    ap.add_argument("--ssm50-csv", default=None, help="optional second shape model, reported as a variant")
    ap.add_argument("--axis-dir", default=None, help="folder with chord_axis_<deg>.csv (04_measure_centroid_chord.py)")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    R = args.raters

    L = {r: f"Observer {i}" for i, r in enumerate(R, start=1)}
    L.update({"raters_mean": "Mean of observers", "chord": "Centroid chord", "chord_manual_seg": "Centroid chord (manual seg.)",
              "ssm": "Shape model (15-60)", "ssm50": "Shape model, second variant", "parallel": "Longest line parallel to axis",
              "longest": "Longest line within ±20°", "variant": "Centroid chord (axis variant)"})

    d = load(args, L)
    samples = cluster_samples(d["infant"])

    has_ssm = "ssm" in d
    methods = ["chord"] + (["ssm"] if has_ssm else [])

    print(f"{len(d)} images, {d['infant'].nunique()} infants, observers: {', '.join(R)}")

    def agree(a, b, data=d):
        row = agreement(data, a, b, samples)
        return {**row, "reference": L[a], "test": L[b]}

    def comp(ref, a, b, data=d):
        row = compare_abs(data, samples, ref, a, b)
        return {**row, "reference": L[ref], "a": L[a], "b": L[b]}

    T = {}

    # descriptives
    T["descriptives"] = pd.DataFrame([
        {"measurement": L[c], "n": len(d), "mean_mm": d[c].mean(), "sd_mm": d[c].std(ddof=1), "median_mm": d[c].median(),
         "min_mm": d[c].min(), "max_mm": d[c].max()}
        for c in R + ["raters_mean", "chord", "chord_manual_seg"] + (["ssm"] if has_ssm else [])
    ])

    # agreement (Tab. 1)
    pairs = list(combinations(R, 2)) + [(r, "chord") for r in R]
    pairs += [("raters_mean", "chord"), ("raters_mean", "chord_manual_seg"), ("chord_manual_seg", "chord")]
    if has_ssm:
        pairs += [(r, "ssm") for r in R] + [("raters_mean", "ssm")]
    T["agreement"] = pd.DataFrame([agree(a, b) for a, b in pairs])

    # leave-one-out and pairwise benchmark
    rows = []
    for r in R:
        for m in methods:
            rows.append({"type": "leave-one-out", **comp(f"consensus_without_{r}", m, r)})
    for r in R:
        for other in R:
            if other != r:
                for m in methods:
                    rows.append({"type": "pairwise", **comp(r, m, other)})
    T["benchmark"] = pd.DataFrame(rows)

    # mean pairwise absolute difference: method vs observers, observers among themselves
    def mean_pairwise(col_pairs):
        return np.mean([np.abs(percent_diff(d[a].to_numpy(float), d[b].to_numpy(float))) for a, b in col_pairs], axis=0)

    inter = mean_pairwise(list(combinations(R, 2)))
    rows = []
    for m in methods:
        v = mean_pairwise([(r, m) for r in R])
        lo, hi, bb = boot(v - inter, np.mean, samples)
        rows.append({"method": L[m], "mean_abs_diff_method_vs_observers_percent": v.mean(),
                     "mean_abs_diff_between_observers_percent": inter.mean(), "difference": (v - inter).mean(),
                     "difference_ci_low": lo, "difference_ci_high": hi, "p_cluster_bootstrap": boot_p(bb),
                     "p_wilcoxon_images": stats.wilcoxon(v, inter).pvalue})
    T["interobserver"] = pd.DataFrame(rows)

    # overall ICC
    rows = []
    for cols in [R] + [R + [m] for m in methods]:
        v = d[cols].to_numpy(float)
        lo, hi, _ = boot(v, lambda x: icc(x)["icc_2_1"], samples)
        rows.append({"measurements": " + ".join(L[c] for c in cols), "icc_2_1": icc(v)["icc_2_1"], "ci_low": lo, "ci_high": hi})
    T["icc_overall"] = pd.DataFrame(rows)

    # measurement variants vs mean of observers (Sec. 3.3)
    best = np.abs(percent_diff(d["raters_mean"].to_numpy(float), d["chord"].to_numpy(float)))
    rows = []
    for v in [c for c in ("chord", "chord_manual_seg", "parallel", "ssm", "ssm50", "longest") if c in d]:
        a = agree("raters_mean", v)
        row = {k: a[k] for k in ("test", "bias_percent", "bias_ci_low", "bias_ci_high", "loa_lower_percent",
                                 "loa_upper_percent", "mean_abs_diff_percent", "icc_2_1")}
        row["leave_one_out"] = "; ".join(
            f"{L[r]}: {c['mean_abs_diff_a_percent']:.1f} vs {c['mean_abs_diff_b_percent']:.1f} (p {fmt_p(c['p_cluster_bootstrap'])})"
            for r in R for c in [compare_abs(d, samples, f"consensus_without_{r}", v, r)]
        )
        if v != "chord":
            e = np.abs(percent_diff(d["raters_mean"].to_numpy(float), d[v].to_numpy(float)))
            row["p_vs_centroid_chord_cluster"] = boot_p(boot(e - best, np.mean, samples)[2])
        rows.append(row)
    T["variants"] = pd.DataFrame(rows)

    # axis window sensitivity (Sec. 3.3)
    if args.axis_dir:
        rows = []
        files = sorted(Path(args.axis_dir).glob("chord_axis_*.csv"), key=lambda p: int(p.stem.split("_")[-1]))
        for f in files:
            angle = int(f.stem.split("_")[-1])
            v = pd.read_csv(f, dtype={"sample_id": str})[["sample_id", "height_mm", "pca_angle_deg"]]
            v = v.rename(columns={"height_mm": "variant", "pca_angle_deg": "free_axis_angle_deg"})
            m = d.drop(columns=["variant", "free_axis_angle_deg"], errors="ignore").merge(v, on="sample_id")
            a = agreement(m, "raters_mean", "variant", samples)
            row = {"axis_limit_deg": angle, "axis_limited_images": int((m["free_axis_angle_deg"].abs() > angle).sum()),
                   "bias_percent": a["bias_percent"], "loa_lower": a["loa_lower_percent"], "loa_upper": a["loa_upper_percent"],
                   "mean_abs_diff_percent": a["mean_abs_diff_percent"]}
            for r in R:
                c = compare_abs(m, samples, f"consensus_without_{r}", "variant", r)
                row[f"leave_one_out_{r}"] = f"{c['mean_abs_diff_a_percent']:.1f} vs {c['mean_abs_diff_b_percent']:.1f} (p {fmt_p(c['p_cluster_bootstrap'])})"
            rows.append(row)
        T["axis"] = pd.DataFrame(rows)

    # postmenstrual age (Sec. 3.3)
    x = d["pma_weeks"].to_numpy(float)
    rows = []
    for a, b in list(combinations(R, 2)) + [(r, "chord") for r in R] + [("raters_mean", m) for m in methods]:
        pct = percent_diff(d[a].to_numpy(float), d[b].to_numpy(float))
        for outcome, y in (("absolute difference [%]", np.abs(pct)), ("bias [%]", pct)):
            bb = np.array([stats.linregress(x[i], y[i]).slope for i in samples])
            rows.append({"comparison": f"{L[b]} vs {L[a]}", "outcome": outcome, "slope_per_week": stats.linregress(x, y).slope,
                         "ci_low": np.percentile(bb, 2.5), "ci_high": np.percentile(bb, 97.5), "p_cluster": boot_p(bb)})
    T["age"] = pd.DataFrame(rows)

    # area vs height
    v = d[["area_mm2", "chord", "raters_mean"]].to_numpy(float)
    rows = []
    for col, name in ((1, "chord"), (2, "raters_mean")):
        r_lo, r_hi, _ = boot(v, lambda a: stats.pearsonr(a[:, 0], a[:, col])[0], samples)
        k_lo, k_hi, _ = boot(v, lambda a: stats.linregress(np.log(a[:, col]), np.log(a[:, 0])).slope, samples)
        fit = stats.linregress(np.log(v[:, col]), np.log(v[:, 0]))
        rows.append({"height": L[name], "pearson_r": stats.pearsonr(v[:, 0], v[:, col])[0], "r_ci_low": r_lo, "r_ci_high": r_hi,
                     "exponent_k": fit.slope, "k_ci_low": k_lo, "k_ci_high": k_hi, "r2_loglog": fit.rvalue ** 2})
    T["area"] = pd.DataFrame(rows)

    # observer line angles (Sec. 2.2)
    rows = []
    for r in R:
        angle = np.degrees(np.arctan2((d[f"{r}_x1_mm"] - d[f"{r}_x0_mm"]).abs(), (d[f"{r}_y1_mm"] - d[f"{r}_y0_mm"]).abs()))
        rows.append({"observer": L[r], "mean_angle_from_vertical_deg": angle.mean(), "n_above_20deg": int((angle > 20).sum()),
                     "max_deg": angle.max()})
    T["angles"] = pd.DataFrame(rows)

    # segmentation (Sec. 3.1)
    rows = []
    for name, g in [("all", d)] + list(d.groupby("split")):
        rows.append({"images": name, "n": len(g), "dice_mean": g["dice"].mean(), "dice_sd": g["dice"].std(ddof=1),
                     "dice_median": g["dice"].median(), "dice_min": g["dice"].min(), "dice_max": g["dice"].max(),
                     "hd95_median_mm": g["hd95_mm"].median(), "hd95_max_mm": g["hd95_mm"].max()})
    T["segmentation"] = pd.DataFrame(rows)

    out = Path(args.output_dir)
    (out / "tables").mkdir(parents=True, exist_ok=True)

    for name, t in T.items():
        t.to_csv(out / "tables" / f"{name}.csv", index=False)

    write_summary(out / "summary.md", d, T, L, R, methods)
    print((out / "summary.md").read_text())


def write_summary(path: Path, d, T, L, R, methods):

    a = T["agreement"].set_index(["test", "reference"])

    def row(test, ref):
        x = a.loc[(L[test], L[ref])]
        return (f"| {L[test]} vs {L[ref]} | {x.bias_percent:+.1f} ({x.bias_ci_low:+.1f} to {x.bias_ci_high:+.1f}) | "
                f"{x.loa_lower_percent:+.1f} to {x.loa_upper_percent:+.1f} | {x.icc_2_1:.2f} ({x.icc_ci_low:.2f}–{x.icc_ci_high:.2f}) | "
                f"{x.mean_abs_diff_percent:.1f} | {x.mae_mm:.2f} |")

    def table(df):
        cells = [[f"{v:.3g}" if isinstance(v, float) else str(v) for v in r] for r in df.itertuples(index=False)]
        return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)] + ["| " + " | ".join(c) + " |" for c in cells])

    b = T["benchmark"]

    lines = [
        "# Vermis height: all numbers",
        "",
        f"{len(d)} images of {d['infant'].nunique()} infants. Differences in % of the mean of both measurements; "
        "LoA for repeated measures; CIs and p from an infant-level cluster bootstrap.",
        "",
        "## Agreement (Tab. 1)",
        "",
        "| Comparison | Bias % (95% CI) | 95% LoA % | ICC(2,1) (95% CI) | MAD % | MAE mm |",
        "|---|---|---|---|---|---|",
        *[row(t, r) for r, t in combinations(R, 2)],
        *[row("chord", r) for r in R],
        row("chord", "raters_mean"), row("chord_manual_seg", "raters_mean"), row("chord", "chord_manual_seg"),
        *([row("ssm", r) for r in R] + [row("ssm", "raters_mean")] if "ssm" in methods else []),
        "",
        "## Method vs inter-observer variability",
        "",
        *[f"- Mean pairwise: {x.method} {x.mean_abs_diff_method_vs_observers_percent:.1f}% vs observers "
          f"{x.mean_abs_diff_between_observers_percent:.1f}% (difference {x.difference:+.1f}, 95% CI "
          f"{x.difference_ci_low:+.1f} to {x.difference_ci_high:+.1f}; p {fmt_p(x.p_cluster_bootstrap)})"
          for x in T["interobserver"].itertuples()],
        "",
        "| Type | Method | Compared with | Reference | Method % | Observer % | p (cluster) |",
        "|---|---|---|---|---|---|---|",
        *[f"| {x.type} | {x.a} | {x.b} | {x.reference} | {x.mean_abs_diff_a_percent:.1f} | {x.mean_abs_diff_b_percent:.1f} | "
          f"{fmt_p(x.p_cluster_bootstrap)} |" for x in b.itertuples()],
        "",
        "## ICC(2,1) overall",
        "",
        *[f"- {x.measurements}: {x.icc_2_1:.3f} ({x.ci_low:.3f}–{x.ci_high:.3f})" for x in T["icc_overall"].itertuples()],
        "",
        "## Descriptives [mm]",
        "",
        *[f"- {x.measurement}: {x.mean_mm:.1f} ± {x.sd_mm:.1f} (range {x.min_mm:.1f}–{x.max_mm:.1f})" for x in T["descriptives"].itertuples()],
        "",
        "## Segmentation",
        "",
        table(T["segmentation"]),
        "",
        "## Measurement variants vs mean of observers",
        "",
        table(T["variants"]),
        "",
    ]

    if "axis" in T:
        lines += ["## Axis window sensitivity", "", table(T["axis"]), ""]

    lines += [
        "## Postmenstrual age", "", table(T["age"]), "",
        "## Area vs height", "", table(T["area"]), "",
        "## Observer line angles", "", table(T["angles"]), "",
        "## Descriptive only (threshold not prespecified)", "",
        *[f"- {x.test} vs {x.reference}: {x.within_10pct_percent_descriptive:.0f}% within ±10%"
          for x in T["agreement"].itertuples() if x.reference == L["raters_mean"]],
        "",
    ]

    path.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
