# Modeling Approach

## 1) IQR Outlier Detection
Per-feature outlier flags based on:
- lower bound = Q1 - 1.5 * IQR
- upper bound = Q3 + 1.5 * IQR

Sample-level label:
- `Sample_Outlier_1` = flagged if >=2 features are outliers

## 2) One-Class SVM
- Trained on standardized features
- Baseline setting used in notebook: `nu=0.026`, `gamma=0.2`
- Useful for nonlinear boundary detection of normal behavior

## 3) Isolation Forest
- Trained on original feature space
- Baseline contamination in notebook: `0.026`
- Randomized partitioning isolates rare points efficiently

## Why multiple methods?
Different detectors impose different assumptions. Agreement across methods increases confidence in candidate anomalies when labels are unavailable.
