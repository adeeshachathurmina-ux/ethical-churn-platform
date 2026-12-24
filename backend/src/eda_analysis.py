"""
Step 1: Exploratory Data Analysis (EDA) & Statistical Hypothesis Testing
Modules applied:
  - Introduction to Data Science (Data Cleaning & EDA)
  - Data Science in Python (Pandas, Matplotlib, Seaborn)
  - Statistics for Data Science (Chi-Square Test, Welch's t-test)
  - Ethics in Data Science (Checking demographic patterns early)
"""

from pathlib import Path
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")  # Save charts without opening pop-up windows
import matplotlib.pyplot as plt
import seaborn as sns

# 1. File paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "telco_churn.csv"
CHARTS_DIR = BASE_DIR / "notebooks" / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)


def run_eda() -> None:
    print("=" * 65)
    print("STEP 1: TELCO CUSTOMER CHURN - EDA & STATISTICAL ANALYSIS")
    print("=" * 65)

    # 2. Load the raw dataset
    df = pd.read_csv(DATA_PATH)
    print(f"\n[1] Dataset Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"    Columns: {list(df.columns)}")

    # 3. Data Quality Check (Classic real-world bug: TotalCharges has blank strings ' ')
    print("\n[2] Data Cleaning Check:")
    print(f"    Original TotalCharges dtype: {df['TotalCharges'].dtype}")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing_total = int(df["TotalCharges"].isna().sum())
    print(f"    Blank/Missing TotalCharges found: {missing_total} rows (all with tenure == 0)")

    # Fill missing TotalCharges with 0 for new customers (tenure == 0)
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    print(f"    Total missing values after cleaning: {int(df.isna().sum().sum())}")

    # 4. Target Variable Overview (Churn)
    churn_counts = df["Churn"].value_counts()
    churn_rate = (df["Churn"] == "Yes").mean() * 100
    print("\n[3] Target Variable (Churn) Summary:")
    print(f"    No  (Stayed): {churn_counts['No']} ({100 - churn_rate:.2f}%)")
    print(f"    Yes (Left)  : {churn_counts['Yes']} ({churn_rate:.2f}%)")

    # 5. Statistical Hypothesis Tests (Statistics for Data Science)
    print("\n[4] Statistical Hypothesis Tests (alpha = 0.05):")

    # Test A: Chi-Square Test — Contract Type vs Churn
    contract_table = pd.crosstab(df["Contract"], df["Churn"])
    chi2_c, p_c, _, _ = stats.chi2_contingency(contract_table)
    print("\n    (A) Chi-Square Test: Contract Type vs Churn")
    for contract_name, row in contract_table.iterrows():
        rate = row["Yes"] / (row["Yes"] + row["No"]) * 100
        print(f"        - {contract_name:16s}: {rate:5.2f}% churn ({row['Yes']}/{row['Yes'] + row['No']})")
    print(f"        Chi2 = {chi2_c:.2f}, p-value = {p_c:.4e} -> {'SIGNIFICANT' if p_c < 0.05 else 'NOT significant'}")

    # Test B: Welch's Two-Sample t-test — MonthlyCharges (Churned vs Stayed)
    churned_charges = df.loc[df["Churn"] == "Yes", "MonthlyCharges"]
    stayed_charges = df.loc[df["Churn"] == "No", "MonthlyCharges"]
    t_stat, p_t = stats.ttest_ind(churned_charges, stayed_charges, equal_var=False)
    print("\n    (B) Welch's t-test: MonthlyCharges (Churned vs Stayed)")
    print(f"        - Mean MonthlyCharges (Churned): ${churned_charges.mean():.2f}")
    print(f"        - Mean MonthlyCharges (Stayed) : ${stayed_charges.mean():.2f}")
    print(f"        t-stat = {t_stat:.2f}, p-value = {p_t:.4e} -> {'SIGNIFICANT' if p_t < 0.05 else 'NOT significant'}")

    # Test C: Ethics Preview — Demographic Churn Rates (Gender & SeniorCitizen)
    print("\n    (C) Ethics Preview: Demographic Churn Differences")
    for col in ["gender", "SeniorCitizen"]:
        ct = pd.crosstab(df[col], df["Churn"])
        chi2_d, p_d, _, _ = stats.chi2_contingency(ct)
        rates = (ct["Yes"] / ct.sum(axis=1) * 100).to_dict()
        rates_str = ", ".join(f"{k}: {v:.2f}%" for k, v in rates.items())
        print(f"        - {col:14s} -> {rates_str} | p-value = {p_d:.4e}")

    # 6. Generate Clean EDA Charts
    sns.set_theme(style="whitegrid")

    # Chart 1: Overall Churn Distribution
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=df, x="Churn", hue="Churn", palette=["#2E86AB", "#E63946"], legend=False)
    ax.set_title("Customer Churn Distribution (Total: 7,043)")
    ax.set_xlabel("Customer Churned?")
    ax.set_ylabel("Number of Customers")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "01_churn_distribution.png", dpi=150)
    plt.close()

    # Chart 2: Churn Rate by Contract Type
    contract_rates = (
        df.groupby("Contract")["Churn"]
        .apply(lambda s: (s == "Yes").mean() * 100)
        .reset_index(name="ChurnRate")
    )
    plt.figure(figsize=(7, 4))
    ax = sns.barplot(data=contract_rates, x="Contract", y="ChurnRate", hue="Contract", palette="viridis", legend=False)
    ax.set_title("Churn Rate (%) by Contract Type")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_ylim(0, 50)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "02_churn_by_contract.png", dpi=150)
    plt.close()

    # Chart 3: Monthly Charges Distribution by Churn
    plt.figure(figsize=(7, 4))
    ax = sns.boxplot(data=df, x="Churn", y="MonthlyCharges", hue="Churn", palette=["#2E86AB", "#E63946"], legend=False)
    ax.set_title("Monthly Charges: Stayed vs Churned Customers")
    ax.set_ylabel("Monthly Charges ($)")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "03_monthly_charges_vs_churn.png", dpi=150)
    plt.close()

    print(f"\n[5] Saved 3 EDA charts to: {CHARTS_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    run_eda()
