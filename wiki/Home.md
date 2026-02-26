# Maritime Engine Anomaly Detection Wiki

## Overview
This project operationalizes unsupervised anomaly detection for marine engine telemetry using:
- IQR-based rule detection
- One-Class SVM
- Isolation Forest
- Cross-method overlap analysis

The goal is to detect abnormal engine operating patterns without requiring labeled fault data.

## Why this matters
In maritime operations, anomaly detection supports:
- early fault investigation
- reduced unplanned downtime
- more focused maintenance diagnostics

## Quick Links
- [Architecture](Architecture)
- [Data Dictionary](Data-Dictionary)
- [Modeling Approach](Modeling-Approach)
- [Evaluation Strategy](Evaluation-Strategy)
- [Results](Results)
- [Reproducibility](Reproducibility)
- [Roadmap](Roadmap)

## Key Quantitative Results
From notebook run outputs:
- IQR (`Sample_Outlier_1`): **422** anomalies (**2.16%**)
- One-Class SVM (`nu=0.026`, `gamma=0.2`): **506** anomalies (**2.6%**)
- Isolation Forest (`contamination=0.026`): **508** anomalies (**2.6%**)
- Detected by all 3 methods: **144** samples
