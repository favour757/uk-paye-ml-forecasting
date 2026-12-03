# UK PAYE Wage Forecasting & Industry Segmentation (ML Analysis)

**Author:** Favour Nwaofili  
**Portfolio:** [github.com/favour757](https://github.com/favour757) | [LinkedIn](https://www.linkedin.com/in/nwaofili-favour/)  
**Tech Stack:** `Python` · `Pandas` · `NumPy` · `Scikit-Learn` · `Matplotlib` · `Seaborn` · `Jupyter`

---

## 1. Project Overview

This project investigates structural wage dynamics, payroll volatility, and aggregate income forecasting across **UK industry sectors (July 2014 – July 2025)** using **PAYE Real-Time Information (RTI)** monthly datasets (`Employees (Industry)` and `Mean Pay (Industry)`).

Building on an academic literature review of machine learning applications in tax revenue forecasting and compliance risk modelling, the project implements an end-to-end data science workflow:
1. **Literature Review** comparing econometric vs. machine learning approaches to tax and payroll forecasting.
2. **Exploratory Data Analysis (EDA)** uncovering industry employment–wage correlations and sector-level wage volatility.
3. **Data Preprocessing** featuring median imputation, IQR outlier filtering, feature scaling (`StandardScaler`), and chronological time-based splitting to prevent data leakage.
4. **Supervised Machine Learning** benchmarking **Linear Regression**, **Ridge Regression (L2 regularisation)**, and **Random Forest Regressor** for out-of-sample UK aggregate pay prediction.
5. **Unsupervised Machine Learning** applying **K-Means Clustering** validated with the Elbow Method and Silhouette analysis to uncover structural industry groupings.

---

## 2. Key Findings & Model Results

### Exploratory Data Analysis
* **Employment vs. Mean Pay Correlation:** Strong positive correlations appear in sectors such as **Health & Social Work**, **Water Supply**, **Professional, Scientific & Technical**, and **Education**, whereas **Wholesale & Retail** and **Manufacturing** exhibit negative correlations between headcount and mean pay over the 2014–2025 window.
* **Wage Volatility (Standard Deviation):** **Finance & Insurance** displays the highest pay volatility, followed by **Mining & Quarrying** and **Information & Communication**, while **Accommodation & Food Services**, **Public Administration**, and **Households** demonstrate comparatively lower dispersion.

### Supervised Learning: Time-Based Out-of-Sample Forecasting
* **Train / Test Split:** Chronological split — Training (`< 2023-06-01`) vs. Out-of-Sample Test (`>= 2023-06-01`), preventing look-ahead leakage.
* **Preprocessing:** Missing values imputed (`SimpleImputer`), extreme UK total pay outliers filtered via `1.5 × IQR`, and numeric features standardised via `StandardScaler`.

| Model | Mean Absolute Error (MAE) | R² Score | Key Takeaway |
| :--- | :---: | :---: | :--- |
| **Ridge Regression (`alpha=1.0`)** | **0.0153** | **0.9983** | **Best overall performance** — L2 regularisation handles multicollinearity across correlated UK sectors. |
| **Linear Regression** | 0.0227 | 0.9969 | Strong interpretable baseline confirming predominantly linear aggregate wage structure. |
| **Random Forest Regressor (`n=200`)** | 0.2122 | 0.4765 | Tree-based ensemble struggles to extrapolate beyond the historical training range in a chronological time split. |

> **Insight:** Regularised linear models (**Ridge Regression**) significantly outperform tree ensembles for macroeconomic wage aggregation under chronological splits because tree models cannot extrapolate upward wage trends outside the training range.

### Unsupervised Learning: K-Means Industry Segmentation
* Evaluated candidate cluster counts (`k = 2` to `k = 5`) using both the **Elbow Method (Inertia)** and **Silhouette Score**:
  * `k = 2`: Silhouette = `0.4364`
  * `k = 3`: Silhouette = `0.3818` *(selected for economic interpretability aligned with elbow inflection)*
  * `k = 4`: Silhouette = `0.4434`
  * `k = 5`: Silhouette = `0.3816`
* **Identified Economic Segments (`k = 3`):**
  1. **Cluster 0:** Moderate Employees — Moderate PAYE
  2. **Cluster 1:** High Employees — High PAYE
  3. **Cluster 2:** Lower Employees — Relatively Higher Wage Intensity

---

## 3. Repository Structure

```text
uk-paye-ml-forecasting/
├── README.md                          # Project overview, methodology & verified results
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Repository hygiene rules
├── docs/
│   └── literature_review.md           # Structured review of 5 ML tax-forecasting papers + references
├── notebooks/
│   └── uk_paye_ml_analysis.ipynb      # Full end-to-end Jupyter Notebook (EDA, Preprocessing, ML, Clustering)
└── src/
    └── paye_ml_pipeline.py            # Modular Python script version of the ML workflow
```

---

## 4. How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/favour757/uk-paye-ml-forecasting.git
   cd uk-paye-ml-forecasting
   ```

2. **Create a virtual environment & install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate        # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Place the UK PAYE RTI Excel dataset** in `data/COMP 1886 - Coursework Dataset.xlsx` (sheets: `Employees (Industry)` and `Mean Pay (industry)`).

4. **Run the pipeline or explore interactively:**
   ```bash
   python src/paye_ml_pipeline.py --data "data/COMP 1886 - Coursework Dataset.xlsx"
   # Or launch Jupyter:
   jupyter notebook notebooks/uk_paye_ml_analysis.ipynb
   ```

---

## 5. Literature Review Highlights

A full structured comparison of 5 peer-reviewed studies on ML in tax revenue forecasting and compliance risk (Wong & La 2024; Swenson 2024; Yang 2025; Lan 2025; Prasad & Segun 2025) is documented in [`docs/literature_review.md`](./docs/literature_review.md).
