# Results

## Baseline Detection Output
- IQR (`Sample_Outlier_1`): **422** anomalies (**2.16%**)
- One-Class SVM: **506** anomalies (**2.6%**)
- Isolation Forest: **508** anomalies (**2.6%**)

## Overlap Analysis
- Flagged by exactly 1 method: **498**
- Flagged by exactly 2 methods: **253**
- Flagged by all 3 methods: **144**

## PCA Diagnostic
2-component PCA cumulative explained variance: **0.37** (diagnostic visualization only).

## Interpretation
The 2-3% anomaly range aligns with expected low-prevalence detection goals. The intersection set (144) forms a high-priority shortlist for engineering review.
