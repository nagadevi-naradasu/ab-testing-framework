"""
Synthetic A/B Test Data Generator
Generates a realistic dataset for the A/B testing framework.
Fixed random seed = 42 for reproducibility.
"""
import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_USERS = 10000

np.random.seed(RANDOM_SEED)

# Split evenly between control and treatment
n_control = N_USERS // 2
n_treatment = N_USERS // 2

# --- Control group ---
control_converted = np.random.binomial(1, 0.10, n_control)  # 10% baseline
# Revenue: 0 if not converted, log-normal if converted
control_revenue = np.where(
    control_converted == 1,
    np.random.lognormal(mean=3.5, sigma=0.8, size=n_control),
    0.0
)

# --- Treatment group ---
treatment_converted = np.random.binomial(1, 0.12, n_treatment)  # 12% (MDE = +2%)
treatment_revenue = np.where(
    treatment_converted == 1,
    np.random.lognormal(mean=3.65, sigma=0.8, size=n_treatment),
    0.0
)

control_df = pd.DataFrame({
    "user_id": range(1, n_control + 1),
    "group": "control",
    "converted": control_converted,
    "revenue": control_revenue.round(2),
})

treatment_df = pd.DataFrame({
    "user_id": range(n_control + 1, N_USERS + 1),
    "group": "treatment",
    "converted": treatment_converted,
    "revenue": treatment_revenue.round(2),
})

df = pd.concat([control_df, treatment_df], ignore_index=True)
df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

output_path = "data/ab_test_data.csv"
df.to_csv(output_path, index=False)
print(f"Dataset saved to {output_path} — {len(df)} rows")
print(f"Control conversion rate:   {control_converted.mean():.4f}")
print(f"Treatment conversion rate: {treatment_converted.mean():.4f}")
