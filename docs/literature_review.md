# Literature Review: Machine Learning in Tax Forecasting & Compliance

## Scenario Context: PAYG / PAYE Systems & Machine Learning

Payroll withholding schemes—such as Australia's **Pay As You Go (PAYG)** system administered by the Australian Taxation Office (ATO) and the UK's **Pay As You Earn (PAYE)** Real-Time Information (RTI) framework—consolidate employer-deducted income tax into structured, high-frequency reporting streams. Accurate revenue forecasting and compliance risk detection are critical both for government fiscal planning and for reducing corporate underpayment penalties during periods of economic volatility (such as COVID-19).

A key theme across the literature is that **algorithm selection must match the statistical structure of the tax stream**: regularised linear/autoregressive models frequently outperform complex ensembles on stable, aggregate payroll streams, whereas tree-based ensembles and deep learning excel at capturing non-linear compliance risks and volatile revenue series.

---

## Comparative Summary of Research Papers

| Paper | Region & Tax Domain | ML Algorithms Applied | Key Findings & Contributions | Analytical Insights | Limitations & Open Gaps |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **[1] Wong & La (2024)** | Australia (Victoria) — Payroll tax & land transfer duty | AR(4), Ridge, Lasso, Elastic Net, Neural Networks (1992–2022 quarterly data) | ML models do not outperform AR(4) for payroll tax, but slightly outperform baselines for land transfer duty. Effective for dimensionality reduction & COVID-19 robustness testing. | Algorithm choice must match tax stream properties: conventional linear/AR methods suit stable payroll streams, while ML helps on volatile revenue streams. | Aggregate state-level data only; individual taxpayer-level and Single Touch Payroll (STP) real-time data were not incorporated. |
| **[2] Swenson (2024)** | United States — Quarterly corporate income tax payments | Neural Networks, Decision Trees, Random Forest (Compustat 2000–2024) | Deep learning significantly outperforms heuristic "same-as-last-quarter" baselines, remaining resilient during COVID-19 volatility (when US underpayment penalties exceeded $199M in 2020). | Demonstrates ML resilience under economic shocks; automated ML forecasting can help employers minimise withholding errors and penalty interest. | Studied only large publicly traded firms (excluding SMEs) and did not address model interpretability required for tax authority audits. |
| **[3] Yang (2025)** | Regional (China) — General tax compliance risk prediction | SVM, XGBoost, Random Forest (3,232 tax records, 2021–2023) | Random Forest achieved **92–93% accuracy**. Revealed sector-specific risk drivers: tax burden (0.129), profit fluctuation (0.100), audit frequency (0.091) in Manufacturing; profit volatility (0.142) in Services. | Sector-specific ML models can replace generic audit selection rules, enabling targeted compliance interventions and better resource allocation. | Static snapshot analysis; dynamic evolution of compliance risk patterns over time (e.g., integrated with real-time payroll feeds) was not examined. |
| **[4] Lan (2025)** | Enterprise — Tax assessment & risk avoidance (VAT focus) | Two-layer Conditional Deep Learning (quarterly cumulative risk) | Two-layer architecture separates taxable input identification from risk assessment, dynamically recalculating forecasts from historical contributions and collectable amounts. | Multi-layer conditional logic mirrors complex withholding hierarchies (tax-free thresholds, variable brackets, student loan/levy deductions). | Focused on enterprise VAT rather than employee-level payroll withholding rules, requiring domain adaptation. |
| **[5] Prasad & Segun (2025)** | Nigeria — Tax revenue forecasting with causal inference | Machine Learning + Granger Causality | Combines ML forecasting with Granger causality testing to separate true economic drivers of tax collection from spurious correlations. | Causal feature screening helps distinguish genuine payroll drivers (employment growth, wage inflation) from incidental correlations for policy-grade budget forecasts. | Developing-economy institutional context may limit direct transferability; administrative capacity and data quality vary across jurisdictions. |

---

## References

1. Wong, C.H.J. & La, N. (2024). *Applying machine learning in tax revenue forecasting.* Victoria's Economic Bulletin, 8(2).
2. Swenson, C. (2024). *Using Machine Deep Learning AI to Improve Forecasting of Tax Payments for Corporations.* Forecasting, 6(4), pp. 968–984.
3. Yang, L. (2025). *Predictive modeling of tax compliance risks: A comparative study of machine learning approaches.* PLOS ONE, 20(9), e0331715.
4. Lan, Y. (2025). *Enterprise Tax Assessment and Risk Avoidance Based on Deep Learning.* International Journal of Computational Intelligence Systems, 18(1), pp. 1–22.
5. Prasad, R. & Segun, A.A. (2025). *Forecasting Tax Revenue with Machine Learning and Granger Causality.* In 2025 International Conference on Intelligent Control, Computing and Communications (IC3), pp. 557–561. IEEE.
