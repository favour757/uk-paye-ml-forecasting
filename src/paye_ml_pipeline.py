"""
UK PAYE Wage Forecasting & Industry Segmentation Pipeline
---------------------------------------------------------
Modular Python implementation of the UK PAYE RTI analysis (2014–2025):
  1. Exploratory Data Analysis (industry employment–pay correlations & wage volatility)
  2. Data Preprocessing (median imputation, IQR outlier filtering, StandardScaler)
  3. Supervised Forecasting (Linear Regression, Ridge Regression, Random Forest)
  4. Unsupervised Clustering (K-Means with Elbow Method & Silhouette validation)
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, silhouette_score
from sklearn.preprocessing import StandardScaler


def load_data(excel_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Employees and Mean Pay worksheets from the PAYE RTI Excel workbook."""
    emp = pd.read_excel(excel_path, sheet_name="Employees (Industry)", header=5)
    pay = pd.read_excel(excel_path, sheet_name="Mean Pay (industry)", header=5)
    emp["Date"] = pd.to_datetime(emp["Date"], format="mixed")
    pay["Date"] = pd.to_datetime(pay["Date"], format="mixed")
    return emp, pay


def run_eda(emp: pd.DataFrame, pay: pd.DataFrame, output_dir: Path) -> None:
    """Compute and plot employment–pay correlations and industry wage volatility."""
    merged = emp.merge(pay, on="Date", suffixes=("_emp", "_pay"))

    correlations = {
        col: merged[f"{col}_emp"].corr(merged[f"{col}_pay"])
        for col in emp.columns[1:-1]
    }
    corr_df = (
        pd.DataFrame.from_dict(correlations, orient="index", columns=["Correlation"])
        .sort_values(by="Correlation", ascending=False)
    )

    plt.figure(figsize=(10, 6))
    sns.barplot(x=corr_df["Correlation"], y=corr_df.index)
    plt.title("Correlation between Employees and Mean Pay by Industry")
    plt.tight_layout()
    plt.savefig(output_dir / "eda_correlation.png", dpi=150)
    plt.close()

    volatility = pay.set_index("Date").std(numeric_only=True).sort_values(ascending=False)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=volatility.values, y=volatility.index)
    plt.title("Industry Wage Volatility (Std Dev)")
    plt.tight_layout()
    plt.savefig(output_dir / "eda_volatility.png", dpi=150)
    plt.close()


def preprocess_pay(pay: pd.DataFrame) -> pd.DataFrame:
    """Clean metadata columns, impute missing Manufacturing values, filter IQR outliers, and scale."""
    df = pay.drop(columns=[pay.columns[1], pay.columns[2]]).copy()

    # Median imputation on Manufacturing mean pay (robust to economic shock outliers)
    df["Manufacturing"] = df["Manufacturing"].fillna(df["Manufacturing"].median())

    # IQR-based outlier removal on aggregate UK pay
    q1 = df["UK"].quantile(0.25)
    q3 = df["UK"].quantile(0.75)
    iqr = q3 - q1
    df = df[(df["UK"] >= q1 - 1.5 * iqr) & (df["UK"] <= q3 + 1.5 * iqr)].copy()

    # Standardise numeric features
    numeric_cols = df.select_dtypes(include=np.number).columns
    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    return df


def run_supervised_models(pay_scaled: pd.DataFrame) -> pd.DataFrame:
    """Train and evaluate Linear, Ridge, and Random Forest models using a chronological split."""
    train = pay_scaled[pay_scaled["Date"] < "2023-06-01"]
    test = pay_scaled[pay_scaled["Date"] >= "2023-06-01"]

    X_train = train.drop(columns=["Date", "UK"])
    y_train = train["UK"]
    X_test = test.drop(columns=["Date", "UK"])
    y_test = test["UK"]

    imputer = SimpleImputer(strategy="mean")
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression (alpha=1.0)": Ridge(alpha=1.0),
        "Random Forest (n=200)": RandomForestRegressor(n_estimators=200, random_state=42),
    }

    results = []
    for name, model in models.items():
        model.fit(X_train_imp, y_train)
        preds = model.predict(X_test_imp)
        results.append(
            {
                "Model": name,
                "MAE": mean_absolute_error(y_test, preds),
                "R2": r2_score(y_test, preds),
            }
        )

    results_df = pd.DataFrame(results).sort_values(by="MAE")
    print("\n=== Supervised Model Evaluation (Time-Based Split >= 2023-06-01) ===")
    print(results_df.to_string(index=False))
    return results_df


def run_kmeans_clustering(emp: pd.DataFrame, pay_scaled: pd.DataFrame, output_dir: Path) -> None:
    """Perform K-Means clustering on Employees vs PAYE with Elbow and Silhouette diagnostics."""
    combined = pd.DataFrame(
        {
            "Employees": emp.iloc[:50, 21].values,
            "PAYE": pay_scaled.iloc[:50, 21].values,
        }
    )
    scaled = StandardScaler().fit_transform(combined)

    # Elbow diagnostics
    inertia = []
    for k in range(1, 10):
        km = KMeans(n_clusters=k, random_state=42, n_init="auto")
        km.fit(scaled)
        inertia.append(km.inertia_)

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, 10), inertia, marker="o")
    plt.title("Elbow Method for Optimal K")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Inertia")
    plt.tight_layout()
    plt.savefig(output_dir / "kmeans_elbow.png", dpi=150)
    plt.close()

    # Silhouette scores
    print("\n=== K-Means Silhouette Scores ===")
    for k in range(2, 6):
        km = KMeans(n_clusters=k, random_state=42, n_init="auto")
        labels = km.fit_predict(scaled)
        print(f"k={k}, Silhouette={silhouette_score(scaled, labels):.4f}")

    # Final k=3 clustering
    kmeans = KMeans(n_clusters=3, random_state=42, n_init="auto")
    combined["Cluster"] = kmeans.fit_predict(scaled)

    plt.figure(figsize=(8, 6))
    for cluster_id in sorted(combined["Cluster"].unique()):
        cluster_data = combined[combined["Cluster"] == cluster_id]
        plt.scatter(cluster_data["Employees"], cluster_data["PAYE"], label=f"Cluster {cluster_id}")
    plt.title("KMeans Clusters (Employees vs PAYE)")
    plt.xlabel("Employees")
    plt.ylabel("PAYE (Standardised)")
    plt.legend(title="Cluster ID")
    plt.tight_layout()
    plt.savefig(output_dir / "kmeans_clusters.png", dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run UK PAYE ML Forecasting & Clustering Pipeline.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/COMP 1886 - Coursework Dataset.xlsx"),
        help="Path to the UK PAYE RTI Excel workbook.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs"),
        help="Directory to save generated visualisations.",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    emp, pay = load_data(args.data)
    run_eda(emp, pay, args.output)
    pay_scaled = preprocess_pay(pay)
    run_supervised_models(pay_scaled)
    run_kmeans_clustering(emp, pay_scaled, args.output)


if __name__ == "__main__":
    main()
