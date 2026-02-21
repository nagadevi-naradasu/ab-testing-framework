# A/B Testing Framework

A reusable, fully automated Python framework for designing, analyzing, and reporting A/B tests. This framework covers the full lifecycle: **experiment design** (power analysis & sample size calculation), **statistical hypothesis testing** (Chi-square and Welch's t-test), **effect size measurement**, and **automated report + visualization generation** — all containerized with Docker for reproducibility.

---

## Project Structure

```
/
├── config/
│   └── experiment_config.json   # Experiment parameters (alpha, power, metrics)
├── data/
│   ├── ab_test_data.csv         # Sample A/B test dataset (10,000 users)
│   └── generate_data.py         # Script used to generate the synthetic dataset
├── output/
│   ├── report.json              # Machine-readable analysis results
│   ├── report.md                # Human-readable Markdown report
│   └── plots/
│       ├── conversion_rate_comparison.png
│       ├── revenue_distribution.png
│       ├── power_analysis.png
│       ├── sample_size_curve.png
│       └── summary_dashboard.png
├── src/
│   └── analysis.py              # Core analysis pipeline
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env                         # Environment variable values
├── .env.example                 # Template documenting env vars
└── README.md
```

---

## Methodology

### 1. Power Analysis (Sample Size Calculation)

Before running an A/B test, we calculate the minimum sample size required to detect a meaningful effect with statistical confidence. This prevents:
- **Underpowered tests**: too few users → miss real effects (Type II error)
- **Overpowered tests**: too many users → waste resource, detect trivial effects

We use:
- **Proportions (conversion rate)**: `statsmodels NormalIndPower` with Cohen's h effect size
- **Continuous (revenue)**: `statsmodels TTestIndPower` with Cohen's d

Key parameters (configured in `experiment_config.json`):
| Parameter | Value | Meaning |
|-----------|-------|---------|
| `alpha` | 0.05 | 5% false positive rate (Type I error) |
| `power` | 0.80 | 80% chance of detecting real effect (1 - Type II error) |
| `baseline_conversion_rate` | 0.10 | Current conversion rate (10%) |
| `minimum_detectable_effect` | 0.02 | Smallest lift worth detecting (2 percentage points) |

### 2. Hypothesis Tests

#### Chi-Square Test (Conversion Rate — Categorical Metric)
- **H₀ (null):** Conversion rate is equal in control and treatment groups
- **H₁ (alternative):** Conversion rate differs between groups
- **Method:** `scipy.stats.chi2_contingency` on a 2×2 contingency table
- **Effect size:** Cohen's h

#### Welch's Two-Sample T-Test (Revenue — Continuous Metric)
- **H₀ (null):** Mean revenue is equal in control and treatment groups
- **H₁ (alternative):** Mean revenue differs between groups
- **Method:** `scipy.stats.ttest_ind(equal_var=False)` — Welch's variant, robust to unequal variances
- **Pre-check:** Levene's test used to validate variance assumption
- **Effect size:** Cohen's d

### 3. Effect Size Interpretation

A statistically significant result (small p-value) does **not** automatically mean a business-meaningful result. We always report effect sizes:

| Effect Size | Cohen's d / h |
|-------------|--------------|
| Negligible  | < 0.2 |
| Small       | 0.2 – 0.5 |
| Medium      | 0.5 – 0.8 |
| Large       | > 0.8 |

### 4. Reproducibility

The dataset was generated with `numpy.random.seed(42)`. All stochastic elements use this fixed seed, ensuring identical results on every run.

---

## Setup & Running

### Option 1: Docker (Recommended — Fully Reproducible)

**Prerequisites:** Docker and Docker Compose installed.

```bash
# Clone and enter the repo
git clone <your-repo-url>
cd ab-testing-framework

# Run the full analysis pipeline (builds image, runs container)
docker-compose run analysis
```

Output files will appear in `./output/` on your host machine (mounted via volumes).

To rebuild the Docker image after any code changes:
```bash
docker-compose build
docker-compose run analysis
```

### Option 2: Native Python

**Prerequisites:** Python 3.10+ and pip.

```bash
# Install dependencies
pip install -r requirements.txt

# Run the analysis
python src/analysis.py
```

---

## Configuration

All experiment parameters are set in `config/experiment_config.json`:

```json
{
  "alpha": 0.05,
  "power": 0.80,
  "metrics": {
    "categorical": {
      "name": "converted",
      "baseline_conversion_rate": 0.10,
      "minimum_detectable_effect": 0.02
    },
    "continuous": {
      "name": "revenue",
      "variant_column": "group",
      "control_group_name": "control",
      "treatment_group_name": "treatment"
    }
  }
}
```

Environment variables (override via `.env`):

| Variable | Default | Description |
|----------|---------|-------------|
| `INPUT_DATA_PATH` | `data/ab_test_data.csv` | Path to input CSV |
| `CONFIG_PATH` | `config/experiment_config.json` | Path to experiment config |
| `OUTPUT_DIR` | `output/` | Directory for all output files |

Copy `.env.example` to `.env` to customize:
```bash
cp .env.example .env
```

---

## Input Data Format

The input CSV must contain these columns:

| Column | Type | Description |
|--------|------|-------------|
| `user_id` | int | Unique user identifier |
| `group` | str | `"control"` or `"treatment"` |
| `converted` | int | Binary outcome: `1` (converted) or `0` (not) |
| `revenue` | float | Revenue generated (0.0 if not converted) |

---

## Output Files

After a successful run, the `output/` directory contains:

| File | Description |
|------|-------------|
| `report.json` | Full results in machine-readable JSON format |
| `report.md` | Human-readable Markdown report with tables and conclusions |
| `plots/conversion_rate_comparison.png` | Bar chart of conversion rates with 95% CI error bars |
| `plots/revenue_distribution.png` | KDE density plot + boxplot of revenue per group |
| `plots/power_analysis.png` | Statistical power curve as a function of sample size |
| `plots/sample_size_curve.png` | Required sample size as a function of MDE |
| `plots/summary_dashboard.png` | Multi-panel summary of all key results |

---

## Sample Results

On the included 10,000-user dataset:

| Metric | Control | Treatment | Lift | p-value | Significant? |
|--------|---------|-----------|------|---------|--------------|
| Conversion Rate | ~9.58% | ~12.36% | +2.78 pp (+29%) | < 0.001 | ✅ Yes |
| Mean Revenue | ~$3.25 | ~$4.27 | +$1.02 (+31%) | < 0.001 | ✅ Yes |

Both metrics show statistically significant improvement in the treatment group, with sample sizes well above the calculated minimum requirement of 7,670 total users (3,835/group).

---

## Error Handling

The pipeline validates:
- File existence for both data CSV and config JSON
- Required columns in the dataset (`user_id`, `group`, `converted`, `revenue`)
- Data types and value ranges (`converted` ∈ {0,1}, `revenue` ≥ 0)
- Unexpected group labels
- Duplicate `user_id` entries (warns + deduplicates)

All errors produce informative messages and a non-zero exit code.

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `numpy` | 1.26.4 | Numerical computation |
| `pandas` | 2.2.2 | Data loading and manipulation |
| `scipy` | 1.13.1 | Chi-square test, t-test, Levene's test |
| `statsmodels` | 0.14.2 | Power analysis |
| `matplotlib` | 3.9.0 | Plotting |
| `seaborn` | 0.13.2 | Enhanced statistical visualizations |
| `python-dotenv` | 1.0.1 | Environment variable loading |

---

## License

MIT License — free to use, modify, and distribute.
