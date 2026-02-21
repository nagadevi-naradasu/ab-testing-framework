"""
A/B Testing Framework — Core Analysis Pipeline
================================================
Performs end-to-end A/B test analysis:
  1. Data loading & validation
  2. Power analysis (sample size calculation)
  3. Chi-square test (categorical: conversion rate)
  4. Two-sample t-test (continuous: revenue)
  5. Effect size calculation (Cohen's h and Cohen's d)
  6. Visualization (5 plots)
  7. Automated report (JSON + Markdown)

Usage:
    python src/analysis.py

Environment variables (see .env):
    INPUT_DATA_PATH  : path to the input CSV
    CONFIG_PATH      : path to experiment_config.json
    OUTPUT_DIR       : directory for output files
"""

import io
import json
import math
import os
import sys
import traceback
from pathlib import Path

# Ensure stdout uses UTF-8 on all platforms (fixes Windows cp1252 issues)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend (works in Docker/headless)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns
from dotenv import load_dotenv
from scipy import stats
from scipy.stats import chi2_contingency, ttest_ind, levene
from statsmodels.stats.power import NormalIndPower, TTestIndPower
from statsmodels.stats.proportion import proportion_effectsize, proportions_ztest

# ──────────────────────────────────────────────
# Global style
# ──────────────────────────────────────────────
PALETTE = {"control": "#4C72B0", "treatment": "#DD8452"}
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


# ══════════════════════════════════════════════
# 1. CONFIGURATION & DATA LOADING
# ══════════════════════════════════════════════

def load_config() -> dict:
    """Load environment variables and experiment configuration JSON."""
    load_dotenv()

    input_path = os.getenv("INPUT_DATA_PATH", "data/ab_test_data.csv")
    config_path = os.getenv("CONFIG_PATH", "config/experiment_config.json")
    output_dir = os.getenv("OUTPUT_DIR", "output/")

    if not Path(config_path).exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        cfg = json.load(f)

    required_keys = {"alpha", "power", "metrics"}
    if not required_keys.issubset(cfg.keys()):
        raise ValueError(f"Config must contain keys: {required_keys}")

    cfg["input_data_path"] = input_path
    cfg["output_dir"] = output_dir
    return cfg


def load_and_validate_data(path: str) -> pd.DataFrame:
    """Load CSV data and validate required columns and types."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pd.read_csv(path)

    required_columns = {"user_id", "group", "converted", "revenue"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Type coercions with informative errors
    df["converted"] = pd.to_numeric(df["converted"], errors="coerce")
    df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce")

    n_nulls = df[["converted", "revenue"]].isnull().sum().sum()
    if n_nulls > 0:
        print(f"  [WARNING] {n_nulls} null values found — dropping affected rows.")
        df = df.dropna(subset=["converted", "revenue"])

    invalid_converted = ~df["converted"].isin([0, 1])
    if invalid_converted.any():
        raise ValueError("Column 'converted' must contain only 0 or 1.")

    if df["revenue"].lt(0).any():
        raise ValueError("Column 'revenue' contains negative values.")

    valid_groups = {"control", "treatment"}
    found_groups = set(df["group"].unique())
    if not found_groups.issubset(valid_groups):
        raise ValueError(f"Unexpected groups in 'group' column: {found_groups - valid_groups}")

    if df["user_id"].duplicated().any():
        n_dup = df["user_id"].duplicated().sum()
        print(f"  [WARNING] {n_dup} duplicate user_ids found — keeping first occurrence.")
        df = df.drop_duplicates(subset="user_id", keep="first")

    print(f"  [OK] Data loaded: {len(df):,} rows, {df['group'].value_counts().to_dict()}")
    return df


# ══════════════════════════════════════════════
# 2. POWER ANALYSIS
# ══════════════════════════════════════════════

def run_power_analysis(cfg: dict) -> dict:
    """
    Calculate required sample size per group for:
      - Categorical metric (proportions): using Normal approximation
      - Continuous metric (revenue): using two-sample t-test power
    
    Null hypothesis (H0): No difference between control and treatment.
    Alternative (H1): A meaningful difference >= MDE exists.
    """
    alpha = cfg["alpha"]
    power = cfg["power"]
    cat_cfg = cfg["metrics"]["categorical"]
    baseline = cat_cfg["baseline_conversion_rate"]
    mde = cat_cfg["minimum_detectable_effect"]
    treatment_rate = baseline + mde

    # --- Categorical: proportions ---
    effect_h = proportion_effectsize(baseline, treatment_rate)
    analysis_prop = NormalIndPower()
    n_categorical = math.ceil(
        analysis_prop.solve_power(effect_size=effect_h, alpha=alpha, power=power, alternative="two-sided")
    )

    # --- Continuous: t-test (using Cohen's d = 0.2 as small effect as placeholder) ---
    analysis_t = TTestIndPower()
    n_continuous = math.ceil(
        analysis_t.solve_power(effect_size=0.2, alpha=alpha, power=power, alternative="two-sided")
    )

    result = {
        "alpha": alpha,
        "target_power": power,
        "categorical": {
            "baseline_conversion_rate": baseline,
            "treatment_conversion_rate": treatment_rate,
            "minimum_detectable_effect": mde,
            "cohens_h": round(effect_h, 6),
            "required_sample_size_per_group": n_categorical,
            "required_total_sample_size": n_categorical * 2,
        },
        "continuous": {
            "assumed_cohens_d": 0.2,
            "required_sample_size_per_group": n_continuous,
            "required_total_sample_size": n_continuous * 2,
        },
    }

    print(f"  [Power Analysis] Categorical: n={n_categorical:,}/group | Continuous: n={n_continuous:,}/group")
    return result


# ══════════════════════════════════════════════
# 3. STATISTICAL TESTS
# ══════════════════════════════════════════════

def run_chi_square_test(df: pd.DataFrame, cfg: dict) -> dict:
    """
    Chi-square test of independence for the conversion metric.
    
    H0: Conversion rate is the same in control and treatment groups.
    H1: Conversion rate differs between control and treatment groups.
    """
    metric = cfg["metrics"]["categorical"]["name"]
    alpha = cfg["alpha"]

    control = df[df["group"] == "control"][metric]
    treatment = df[df["group"] == "treatment"][metric]

    n_control = len(control)
    n_treatment = len(treatment)
    conv_control = control.sum()
    conv_treatment = treatment.sum()

    rate_control = conv_control / n_control
    rate_treatment = conv_treatment / n_treatment
    observed_lift = rate_treatment - rate_control
    relative_lift = (observed_lift / rate_control) * 100 if rate_control > 0 else 0.0

    # Contingency table: [[converted_A, not_converted_A], [converted_B, not_converted_B]]
    contingency = np.array([
        [conv_control, n_control - conv_control],
        [conv_treatment, n_treatment - conv_treatment],
    ])
    chi2, p_value, dof, expected = chi2_contingency(contingency, correction=False)

    # Cohen's h effect size
    effect_h = proportion_effectsize(rate_control, rate_treatment)

    # 95% CI on the lift (Wilson method approximation)
    se = math.sqrt(
        rate_control * (1 - rate_control) / n_control
        + rate_treatment * (1 - rate_treatment) / n_treatment
    )
    z_crit = stats.norm.ppf(1 - alpha / 2)
    ci_lower = observed_lift - z_crit * se
    ci_upper = observed_lift + z_crit * se

    significant = p_value < alpha
    conclusion = (
        "REJECT H0 — Statistically significant difference in conversion rates."
        if significant
        else "FAIL TO REJECT H0 — No statistically significant difference in conversion rates."
    )

    result = {
        "test": "Chi-Square Test of Independence",
        "metric": metric,
        "null_hypothesis": "Conversion rate is equal in control and treatment groups.",
        "alternative_hypothesis": "Conversion rate differs between control and treatment groups.",
        "n_control": int(n_control),
        "n_treatment": int(n_treatment),
        "conversions_control": int(conv_control),
        "conversions_treatment": int(conv_treatment),
        "conversion_rate_control": round(rate_control, 6),
        "conversion_rate_treatment": round(rate_treatment, 6),
        "observed_lift": round(observed_lift, 6),
        "relative_lift_pct": round(relative_lift, 2),
        "confidence_interval_lift_95pct": [round(ci_lower, 6), round(ci_upper, 6)],
        "chi2_statistic": round(chi2, 6),
        "p_value": round(p_value, 8),
        "degrees_of_freedom": int(dof),
        "cohens_h": round(abs(effect_h), 6),
        "statistically_significant": significant,
        "alpha": alpha,
        "conclusion": conclusion,
    }

    print(f"  [Chi-Square] chi2={chi2:.4f}, p={p_value:.6f}, significant={significant}")
    return result


def run_ttest(df: pd.DataFrame, cfg: dict) -> dict:
    """
    Welch's two-sample t-test for the continuous revenue metric.
    Levene's test is first performed to check variance equality.
    
    H0: Mean revenue is equal in control and treatment groups.
    H1: Mean revenue differs between control and treatment groups.
    """
    cont_cfg = cfg["metrics"]["continuous"]
    metric = cont_cfg["name"]
    alpha = cfg["alpha"]

    control_vals = df[df["group"] == "control"][metric].values
    treatment_vals = df[df["group"] == "treatment"][metric].values

    # Levene's test for equal variances
    levene_stat, levene_p = levene(control_vals, treatment_vals)
    equal_var = levene_p > 0.05  # Use equal_var=False (Welch's) if variances differ

    # Two-sample t-test (Welch's by default: equal_var=False)
    t_stat, p_value = ttest_ind(control_vals, treatment_vals, equal_var=False)

    mean_control = float(np.mean(control_vals))
    mean_treatment = float(np.mean(treatment_vals))
    std_control = float(np.std(control_vals, ddof=1))
    std_treatment = float(np.std(treatment_vals, ddof=1))
    mean_diff = mean_treatment - mean_control
    relative_lift = (mean_diff / mean_control) * 100 if mean_control > 0 else 0.0

    # Cohen's d effect size
    pooled_std = math.sqrt((std_control**2 + std_treatment**2) / 2)
    cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0.0

    # 95% CI on mean difference
    n_c, n_t = len(control_vals), len(treatment_vals)
    se_diff = math.sqrt(std_control**2 / n_c + std_treatment**2 / n_t)
    # Welch–Satterthwaite degrees of freedom
    df_welch = (
        (std_control**2 / n_c + std_treatment**2 / n_t) ** 2
        / ((std_control**2 / n_c) ** 2 / (n_c - 1) + (std_treatment**2 / n_t) ** 2 / (n_t - 1))
    )
    t_crit = stats.t.ppf(1 - alpha / 2, df=df_welch)
    ci_lower = mean_diff - t_crit * se_diff
    ci_upper = mean_diff + t_crit * se_diff

    significant = p_value < alpha
    conclusion = (
        "REJECT H0 — Statistically significant difference in mean revenue."
        if significant
        else "FAIL TO REJECT H0 — No statistically significant difference in mean revenue."
    )

    result = {
        "test": "Welch's Two-Sample T-Test",
        "metric": metric,
        "null_hypothesis": "Mean revenue is equal in control and treatment groups.",
        "alternative_hypothesis": "Mean revenue differs between control and treatment groups.",
        "levenes_test": {
            "statistic": round(float(levene_stat), 6),
            "p_value": round(float(levene_p), 8),
            "equal_variances_assumed": bool(equal_var),
        },
        "n_control": int(n_c),
        "n_treatment": int(n_t),
        "mean_control": round(mean_control, 4),
        "mean_treatment": round(mean_treatment, 4),
        "std_control": round(std_control, 4),
        "std_treatment": round(std_treatment, 4),
        "mean_difference": round(mean_diff, 4),
        "relative_lift_pct": round(relative_lift, 2),
        "confidence_interval_diff_95pct": [round(ci_lower, 4), round(ci_upper, 4)],
        "t_statistic": round(float(t_stat), 6),
        "p_value": round(float(p_value), 8),
        "welch_df": round(df_welch, 2),
        "cohens_d": round(cohens_d, 6),
        "statistically_significant": significant,
        "alpha": alpha,
        "conclusion": conclusion,
    }

    print(f"  [T-Test]      t={t_stat:.4f}, p={p_value:.6f}, significant={significant}")
    return result


# ══════════════════════════════════════════════
# 4. VISUALIZATIONS
# ══════════════════════════════════════════════

def generate_plots(df: pd.DataFrame, power_result: dict, chi_result: dict,
                   ttest_result: dict, cfg: dict, output_dir: str) -> list:
    """Generate and save all analysis plots. Returns list of saved file paths."""
    plots_dir = Path(output_dir) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    alpha = cfg["alpha"]
    cat_metric = cfg["metrics"]["categorical"]["name"]
    cont_metric = cfg["metrics"]["continuous"]["name"]
    baseline = cfg["metrics"]["categorical"]["baseline_conversion_rate"]
    mde = cfg["metrics"]["categorical"]["minimum_detectable_effect"]

    # ── Plot 1: Conversion Rate Comparison ──────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    groups = ["Control", "Treatment"]
    rates = [chi_result["conversion_rate_control"], chi_result["conversion_rate_treatment"]]
    n_vals = [chi_result["n_control"], chi_result["n_treatment"]]
    z = stats.norm.ppf(1 - alpha / 2)
    cis = [z * math.sqrt(r * (1 - r) / n) for r, n in zip(rates, n_vals)]
    colors = [PALETTE["control"], PALETTE["treatment"]]
    bars = ax.bar(groups, rates, yerr=cis, capsize=8, color=colors, edgecolor="white",
                  linewidth=1.2, width=0.5, error_kw={"elinewidth": 2, "ecolor": "#555"})
    for bar, rate in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                f"{rate:.2%}", ha="center", va="bottom", fontweight="bold", fontsize=12)
    sig_label = "[SIGNIFICANT] p={:.4f}".format(chi_result["p_value"])
    if not chi_result["statistically_significant"]:
        sig_label = "[NOT SIGNIFICANT] p={:.4f}".format(chi_result["p_value"])
    ax.set_title(f"Conversion Rate by Group\n{sig_label}", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Conversion Rate", fontsize=11)
    ax.set_xlabel("Group", fontsize=11)
    ax.set_ylim(0, max(rates) * 1.35)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    plt.tight_layout()
    p = plots_dir / "conversion_rate_comparison.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p))
    print(f"  [Plot] Saved {p.name}")

    # ── Plot 2: Revenue Distribution ────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    control_rev = df[(df["group"] == "control") & (df[cont_metric] > 0)][cont_metric]
    treat_rev = df[(df["group"] == "treatment") & (df[cont_metric] > 0)][cont_metric]
    for ax_sub, vals, label, color in [
        (axes[0], control_rev, "Control", PALETTE["control"]),
        (axes[0], treat_rev, "Treatment", PALETTE["treatment"]),
    ]:
        sns.kdeplot(vals, ax=ax_sub, label=label, color=color, linewidth=2, fill=True, alpha=0.25)
    axes[0].set_title("Revenue Distribution (Converters Only)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Revenue ($)", fontsize=11)
    axes[0].set_ylabel("Density", fontsize=11)
    axes[0].legend(fontsize=10)

    for vals, label, color in [
        (df[df["group"] == "control"][cont_metric], "Control", PALETTE["control"]),
        (df[df["group"] == "treatment"][cont_metric], "Treatment", PALETTE["treatment"]),
    ]:
        sns.boxplot(y=vals, ax=axes[1], color=color, width=0.35,
                    medianprops={"color": "white", "linewidth": 2}, orient="v",
                    boxprops={"alpha": 0.8})
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Control", "Treatment"], fontsize=11)
    axes[1].set_title(
        f"Revenue Boxplot (All Users)\nMean Δ = ${ttest_result['mean_difference']:.2f} "
        f"(p={ttest_result['p_value']:.4f})",
        fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Revenue ($)", fontsize=11)
    plt.tight_layout()
    p = plots_dir / "revenue_distribution.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p))
    print(f"  [Plot] Saved {p.name}")

    # ── Plot 3: Power Curve ──────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    analysis = NormalIndPower()
    sample_sizes = np.linspace(100, 10000, 500)
    effect_h = power_result["categorical"]["cohens_h"]
    powers = [
        analysis.solve_power(effect_size=effect_h, nobs1=n, alpha=alpha, alternative="two-sided")
        for n in sample_sizes
    ]
    ax.plot(sample_sizes, powers, color="#2196F3", linewidth=2.5, label="Statistical Power")
    ax.axhline(y=cfg["power"], color="#E91E63", linestyle="--", linewidth=1.8,
               label=f"Target Power = {cfg['power']:.0%}")
    ax.axhline(y=0.05, color="#9E9E9E", linestyle=":", linewidth=1.2, label="α boundary")
    req_n = power_result["categorical"]["required_sample_size_per_group"]
    ax.axvline(x=req_n, color="#4CAF50", linestyle="--", linewidth=1.8,
               label=f"Required n = {req_n:,}/group")
    ax.fill_between(sample_sizes, powers, cfg["power"],
                    where=[p >= cfg["power"] for p in powers], alpha=0.1, color="#4CAF50",
                    label="Adequately powered region")
    ax.set_xlabel("Sample Size per Group", fontsize=11)
    ax.set_ylabel("Statistical Power (1 - β)", fontsize=11)
    ax.set_title(
        f"Power Curve — Conversion Rate Test\n"
        f"(Cohen's h = {effect_h:.4f}, α = {alpha}, MDE = {mde:.0%})",
        fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    plt.tight_layout()
    p = plots_dir / "power_analysis.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p))
    print(f"  [Plot] Saved {p.name}")

    # ── Plot 4: Sample Size vs MDE Curve ──────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    mde_range = np.linspace(0.005, 0.10, 200)
    required_ns = []
    for m in mde_range:
        h = proportion_effectsize(baseline, baseline + m)
        try:
            n = analysis.solve_power(effect_size=h, alpha=alpha, power=cfg["power"], alternative="two-sided")
            required_ns.append(min(n, 500000))
        except Exception:
            required_ns.append(np.nan)
    ax.plot(mde_range * 100, required_ns, color="#9C27B0", linewidth=2.5)
    ax.axvline(x=mde * 100, color="#FF5722", linestyle="--", linewidth=1.8,
               label=f"Chosen MDE = {mde:.0%}")
    ax.scatter([mde * 100], [power_result["categorical"]["required_sample_size_per_group"]],
               color="#FF5722", s=100, zorder=5)
    ax.set_xlabel("Minimum Detectable Effect (MDE as % absolute lift)", fontsize=11)
    ax.set_ylabel("Required Sample Size per Group", fontsize=11)
    ax.set_title(
        f"Required Sample Size vs. MDE\n(Baseline = {baseline:.0%}, α = {alpha}, Power = {cfg['power']:.0%})",
        fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:,.0f}"))
    plt.tight_layout()
    p = plots_dir / "sample_size_curve.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p))
    print(f"  [Plot] Saved {p.name}")

    # ── Plot 5: Summary Dashboard ────────────────────────────────────────
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle("A/B Test Analysis Summary Dashboard", fontsize=16, fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

    # Panel A: Conversion rates bar
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.bar(["Control", "Treatment"],
             [chi_result["conversion_rate_control"], chi_result["conversion_rate_treatment"]],
             color=[PALETTE["control"], PALETTE["treatment"]], edgecolor="white", width=0.5)
    ax_a.set_title("Conversion Rate", fontweight="bold")
    ax_a.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.1%}"))
    ax_a.set_ylim(0, max(chi_result["conversion_rate_control"],
                         chi_result["conversion_rate_treatment"]) * 1.3)

    # Panel B: Mean revenue bar
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.bar(["Control", "Treatment"],
             [ttest_result["mean_control"], ttest_result["mean_treatment"]],
             color=[PALETTE["control"], PALETTE["treatment"]], edgecolor="white", width=0.5)
    ax_b.set_title("Mean Revenue ($)", fontweight="bold")
    ax_b.set_ylim(0, max(ttest_result["mean_control"], ttest_result["mean_treatment"]) * 1.3)

    # Panel C: P-values summary (horizontal)
    ax_c = fig.add_subplot(gs[0, 2])
    tests = ["Conversion\n(Chi-Square)", "Revenue\n(T-Test)"]
    pvals = [chi_result["p_value"], ttest_result["p_value"]]
    bar_colors = ["#4CAF50" if p < alpha else "#F44336" for p in pvals]
    bars = ax_c.barh(tests, pvals, color=bar_colors, edgecolor="white", height=0.4)
    ax_c.axvline(x=alpha, color="black", linestyle="--", linewidth=1.5, label=f"α = {alpha}")
    ax_c.set_xlabel("p-value")
    ax_c.set_title("P-Values vs α", fontweight="bold")
    ax_c.legend(fontsize=9)
    for bar, pv in zip(bars, pvals):
        ax_c.text(pv + 0.001, bar.get_y() + bar.get_height() / 2,
                  f"{pv:.4f}", va="center", fontsize=9)

    # Panel D: Power curve (mini)
    ax_d = fig.add_subplot(gs[1, 0:2])
    ax_d.plot(sample_sizes, powers, color="#2196F3", linewidth=2)
    ax_d.axhline(y=cfg["power"], color="#E91E63", linestyle="--", linewidth=1.5,
                 label=f"Target = {cfg['power']:.0%}")
    ax_d.axvline(x=req_n, color="#4CAF50", linestyle="--", linewidth=1.5,
                 label=f"n = {req_n:,}")
    ax_d.set_xlabel("Sample Size per Group")
    ax_d.set_ylabel("Power")
    ax_d.set_title("Power Curve (Conversion)", fontweight="bold")
    ax_d.legend(fontsize=9)
    ax_d.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))

    # Panel E: Effect sizes
    ax_e = fig.add_subplot(gs[1, 2])
    effects = [abs(chi_result["cohens_h"]), abs(ttest_result["cohens_d"])]
    labels = ["Cohen's h\n(Conversion)", "Cohen's d\n(Revenue)"]
    ax_e.barh(labels, effects, color=["#FF9800", "#9C27B0"], edgecolor="white", height=0.4)
    for thresh, label, color in [(0.2, "Small", "#BDBDBD"), (0.5, "Medium", "#757575"),
                                  (0.8, "Large", "#212121")]:
        ax_e.axvline(x=thresh, linestyle=":", color=color, linewidth=1.2, label=label)
    ax_e.set_xlabel("Effect Size")
    ax_e.set_title("Effect Sizes", fontweight="bold")
    ax_e.legend(fontsize=8)

    p = plots_dir / "summary_dashboard.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p))
    print(f"  [Plot] Saved {p.name}")

    return saved


# ══════════════════════════════════════════════
# 5. REPORT GENERATION
# ══════════════════════════════════════════════

def generate_report(power_result: dict, chi_result: dict, ttest_result: dict,
                    df: pd.DataFrame, cfg: dict, plot_paths: list, output_dir: str) -> None:
    """Write JSON and Markdown reports to the output directory."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    n_control = int((df["group"] == "control").sum())
    n_treatment = int((df["group"] == "treatment").sum())

    # ── JSON Report ──────────────────────────────────────────────────────
    report_data = {
        "framework": "A/B Testing Framework",
        "analysis_date": pd.Timestamp.now().isoformat(),
        "dataset": {
            "total_rows": len(df),
            "n_control": n_control,
            "n_treatment": n_treatment,
        },
        "power_analysis": power_result,
        "hypothesis_tests": {
            "chi_square_test": chi_result,
            "t_test": ttest_result,
        },
        "plots_generated": plot_paths,
    }

    class NumpyEncoder(json.JSONEncoder):
        """Custom JSON encoder to handle numpy scalar types."""
        def default(self, obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, (np.bool_,)):
                return bool(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super().default(obj)

    json_path = out / "report.json"
    with open(json_path, "w") as f:
        json.dump(report_data, f, indent=2, cls=NumpyEncoder)
    print(f"  [Report] JSON saved -> {json_path}")

    # ── Markdown Report ──────────────────────────────────────────────────
    alpha = cfg["alpha"]
    sig_chi = "✅ **Significant**" if chi_result["statistically_significant"] else "❌ Not significant"
    sig_t = "✅ **Significant**" if ttest_result["statistically_significant"] else "❌ Not significant"

    md = f"""# A/B Test Analysis Report

**Analysis Date:** {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")}

---

## 1. Experiment Overview

| Parameter | Value |
|-----------|-------|
| Significance Level (α) | {alpha} |
| Target Power (1 - β) | {cfg["power"]:.0%} |
| Total Users | {len(df):,} |
| Control Group | {n_control:,} users |
| Treatment Group | {n_treatment:,} users |

---

## 2. Power Analysis (Sample Size Calculation)

Power analysis determines the minimum sample size needed to detect a meaningful effect with sufficient probability.

### Categorical Metric (Conversion Rate)

| Parameter | Value |
|-----------|-------|
| Baseline Conversion Rate | {power_result["categorical"]["baseline_conversion_rate"]:.2%} |
| Minimum Detectable Effect (MDE) | {power_result["categorical"]["minimum_detectable_effect"]:.2%} |
| Treatment Rate (Baseline + MDE) | {power_result["categorical"]["treatment_conversion_rate"]:.2%} |
| Cohen's h | {power_result["categorical"]["cohens_h"]:.4f} |
| Required Sample Size per Group | **{power_result["categorical"]["required_sample_size_per_group"]:,}** |
| Required Total Sample Size | **{power_result["categorical"]["required_total_sample_size"]:,}** |

> Our dataset has **{n_control:,} + {n_treatment:,} = {len(df):,} users**, which {"exceeds" if len(df) >= power_result["categorical"]["required_total_sample_size"] else "is below"} the required {power_result["categorical"]["required_total_sample_size"]:,}.

### Continuous Metric (Revenue)

| Parameter | Value |
|-----------|-------|
| Assumed Cohen's d | {power_result["continuous"]["assumed_cohens_d"]} (small effect) |
| Required Sample Size per Group | **{power_result["continuous"]["required_sample_size_per_group"]:,}** |
| Required Total Sample Size | **{power_result["continuous"]["required_total_sample_size"]:,}** |

---

## 3. Hypothesis Tests

### 3.1 Chi-Square Test — Conversion Rate

**H₀:** Conversion rate is equal in control and treatment groups.  
**H₁:** Conversion rate differs between groups.

| Metric | Control | Treatment |
|--------|---------|-----------|
| Users | {chi_result["n_control"]:,} | {chi_result["n_treatment"]:,} |
| Conversions | {chi_result["conversions_control"]:,} | {chi_result["conversions_treatment"]:,} |
| Conversion Rate | {chi_result["conversion_rate_control"]:.4%} | {chi_result["conversion_rate_treatment"]:.4%} |
| Absolute Lift | — | **{chi_result["observed_lift"]:+.4%}** |
| Relative Lift | — | **{chi_result["relative_lift_pct"]:+.2f}%** |

| Test Statistic | df | p-value | Cohen's h | Result |
|---|---|---|---|---|
| χ² = {chi_result["chi2_statistic"]:.4f} | {chi_result["degrees_of_freedom"]} | **{chi_result["p_value"]:.6f}** | {chi_result["cohens_h"]:.4f} | {sig_chi} |

**95% CI on lift:** [{chi_result["confidence_interval_lift_95pct"][0]:+.4%}, {chi_result["confidence_interval_lift_95pct"][1]:+.4%}]

**Conclusion:** {chi_result["conclusion"]}

---

### 3.2 Welch's T-Test — Revenue

**H₀:** Mean revenue is equal in control and treatment groups.  
**H₁:** Mean revenue differs between groups.

**Levene's Test for Equal Variances:**  
- Statistic = {ttest_result["levenes_test"]["statistic"]:.4f}, p = {ttest_result["levenes_test"]["p_value"]:.6f}  
- Equal variances assumed: {ttest_result["levenes_test"]["equal_variances_assumed"]} → Using Welch's t-test (robust to unequal variances)

| Metric | Control | Treatment |
|--------|---------|-----------|
| Users | {ttest_result["n_control"]:,} | {ttest_result["n_treatment"]:,} |
| Mean Revenue | ${ttest_result["mean_control"]:.4f} | ${ttest_result["mean_treatment"]:.4f} |
| Std Dev | ${ttest_result["std_control"]:.4f} | ${ttest_result["std_treatment"]:.4f} |
| Mean Difference | — | **${ttest_result["mean_difference"]:+.4f}** |
| Relative Lift | — | **{ttest_result["relative_lift_pct"]:+.2f}%** |

| t-statistic | Welch df | p-value | Cohen's d | Result |
|---|---|---|---|---|
| {ttest_result["t_statistic"]:.4f} | {ttest_result["welch_df"]:.1f} | **{ttest_result["p_value"]:.6f}** | {ttest_result["cohens_d"]:.4f} | {sig_t} |

**95% CI on mean difference:** [${ttest_result["confidence_interval_diff_95pct"][0]:+.4f}, ${ttest_result["confidence_interval_diff_95pct"][1]:+.4f}]

**Conclusion:** {ttest_result["conclusion"]}

---

## 4. Effect Size Interpretation

Effect sizes measure *practical significance* — how large the difference is in real-world terms, independent of sample size.

| Metric | Effect Size | Magnitude |
|--------|-------------|-----------|
| Conversion Rate | Cohen's h = {chi_result["cohens_h"]:.4f} | {"Small (<0.2)" if chi_result["cohens_h"] < 0.2 else "Small (0.2–0.5)" if chi_result["cohens_h"] < 0.5 else "Medium (0.5–0.8)" if chi_result["cohens_h"] < 0.8 else "Large (>0.8)"} |
| Revenue | Cohen's d = {ttest_result["cohens_d"]:.4f} | {"Negligible (<0.2)" if abs(ttest_result["cohens_d"]) < 0.2 else "Small (0.2–0.5)" if abs(ttest_result["cohens_d"]) < 0.5 else "Medium (0.5–0.8)" if abs(ttest_result["cohens_d"]) < 0.8 else "Large (>0.8)"} |

> **Note:** A statistically significant result does not automatically mean a practically meaningful one. Always consider effect size alongside p-values when making product decisions.

---

## 5. Visualizations

The following plots were generated in `output/plots/`:

| Plot | Description |
|------|-------------|
| `conversion_rate_comparison.png` | Bar chart of conversion rates with 95% CI error bars |
| `revenue_distribution.png` | KDE and boxplot of revenue distributions |
| `power_analysis.png` | Statistical power curve vs. sample size |
| `sample_size_curve.png` | Required sample size vs. Minimum Detectable Effect |
| `summary_dashboard.png` | Multi-panel summary of all key results |

---

## 6. Overall Recommendation

| Test | Significant? | Lift | Recommendation |
|------|--------------|----- |----------------|
| Conversion Rate | {chi_result["statistically_significant"]} | {chi_result["relative_lift_pct"]:+.2f}% relative | {"Consider shipping treatment" if chi_result["statistically_significant"] and chi_result["observed_lift"] > 0 else "Do not ship / investigate further"} |
| Revenue | {ttest_result["statistically_significant"]} | {ttest_result["relative_lift_pct"]:+.2f}% relative | {"Consider shipping treatment" if ttest_result["statistically_significant"] and ttest_result["mean_difference"] > 0 else "Do not ship / investigate further"} |

---
*Report generated by the A/B Testing Framework — Python Statistical Analysis Pipeline*
"""

    md_path = out / "report.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"  [Report] Markdown saved -> {md_path}")


# ══════════════════════════════════════════════
# 6. MAIN PIPELINE
# ══════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  A/B Testing Framework — Analysis Pipeline")
    print("=" * 60)

    try:
        print("\n[1/6] Loading configuration...")
        cfg = load_config()
        print(f"      Input: {cfg['input_data_path']}")
        print(f"      Config: {cfg['CONFIG_PATH'] if 'CONFIG_PATH' in cfg else 'experiment_config.json'}")
        print(f"      Output: {cfg['output_dir']}")
    except Exception as e:
        print(f"\n[ERROR] Configuration error: {e}")
        sys.exit(1)

    try:
        print("\n[2/6] Loading & validating data...")
        df = load_and_validate_data(cfg["input_data_path"])
    except Exception as e:
        print(f"\n[ERROR] Data loading error: {e}")
        sys.exit(1)

    try:
        print("\n[3/6] Running power analysis...")
        power_result = run_power_analysis(cfg)
    except Exception as e:
        print(f"\n[ERROR] Power analysis error: {e}")
        sys.exit(1)

    try:
        print("\n[4/6] Running hypothesis tests...")
        chi_result = run_chi_square_test(df, cfg)
        ttest_result = run_ttest(df, cfg)
    except Exception as e:
        print(f"\n[ERROR] Hypothesis testing error: {e}")
        traceback.print_exc()
        sys.exit(1)

    try:
        print("\n[5/6] Generating visualizations...")
        plot_paths = generate_plots(df, power_result, chi_result, ttest_result, cfg, cfg["output_dir"])
    except Exception as e:
        print(f"\n[ERROR] Visualization error: {e}")
        traceback.print_exc()
        sys.exit(1)

    try:
        print("\n[6/6] Generating reports...")
        generate_report(power_result, chi_result, ttest_result, df, cfg, plot_paths, cfg["output_dir"])
    except Exception as e:
        print(f"\n[ERROR] Report generation error: {e}")
        traceback.print_exc()
        sys.exit(1)

    print("\n" + "=" * 60)
    print("  ✅  Analysis complete!")
    print(f"      Output files in: {cfg['output_dir']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
