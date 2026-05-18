"""Generate a realistic synthetic customer churn dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_churn_dataset(n_customers: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Return a DataFrame simulating a telecom/SaaS churn dataset.

    Churn is driven by a realistic combination of tenure, contract type,
    support calls, and monthly charges — not pure randomness.
    """
    rng = np.random.default_rng(seed)

    tenure = rng.integers(1, 73, n_customers)
    monthly_charges = rng.normal(65, 30, n_customers).clip(18, 120)
    total_charges = tenure * monthly_charges * rng.uniform(0.9, 1.1, n_customers)

    num_support_calls = rng.integers(0, 10, n_customers)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n_customers, p=[0.55, 0.25, 0.20])
    payment = rng.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n_customers)
    internet = rng.choice(["DSL", "Fiber optic", "No"], n_customers, p=[0.35, 0.45, 0.20])
    tech_support = rng.choice(["Yes", "No", "No internet service"], n_customers, p=[0.30, 0.50, 0.20])
    streaming = rng.choice(["Yes", "No", "No internet service"], n_customers, p=[0.40, 0.40, 0.20])
    senior = rng.choice([0, 1], n_customers, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], n_customers)

    # Logistic churn probability
    log_odds = (
        -3.5
        + 0.03 * monthly_charges
        - 0.04 * tenure
        + 0.25 * num_support_calls
        + 1.5 * (contract == "Month-to-month").astype(float)
        - 0.8 * (contract == "Two year").astype(float)
        + 0.6 * (internet == "Fiber optic").astype(float)
        + 0.4 * senior
        - 0.3 * (tech_support == "Yes").astype(float)
    )
    churn_prob = 1 / (1 + np.exp(-log_odds))
    churn = (rng.random(n_customers) < churn_prob).astype(int)

    df = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(n_customers)],
        "senior_citizen": senior,
        "partner": partner,
        "tenure_months": tenure,
        "monthly_charges": monthly_charges.round(2),
        "total_charges": total_charges.round(2),
        "num_support_calls": num_support_calls,
        "contract": contract,
        "payment_method": payment,
        "internet_service": internet,
        "tech_support": tech_support,
        "streaming_tv": streaming,
        "churn": churn,
    })

    # Inject ~3% missing values in total_charges (realistic billing lag)
    missing_idx = rng.choice(n_customers, size=int(n_customers * 0.03), replace=False)
    df.loc[missing_idx, "total_charges"] = np.nan

    return df


if __name__ == "__main__":
    df = make_churn_dataset()
    df.to_csv("data/churn_raw.csv", index=False)
    churn_rate = df["churn"].mean()
    print(f"Generated {len(df):,} customers  |  churn rate: {churn_rate:.1%}")
