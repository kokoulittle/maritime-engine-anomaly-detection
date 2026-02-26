# Maritime Engine Anomaly Detection

## 1. Project Title
Maritime Engine Anomaly Detection

## 2. Executive Summary
This repository operationalizes an unsupervised anomaly detection study on marine engine telemetry. The original analytical notebook is preserved unchanged, while reusable modeling logic is extracted into testable Python modules. The productionized pipeline compares rule-based and model-based detectors under a consistent interface and writes machine-readable summaries for downstream reporting.

## 3. Business / Research Context
Marine engine monitoring requires early detection of abnormal operating behavior to reduce unplanned downtime and maintenance cost. In this setting, labeled fault events are often sparse or unavailable, making unsupervised detection a practical baseline for triage and investigation.

## 4. Problem Framing
Given six continuous telemetry variables, detect rare observations that deviate from the dominant operating regime. The notebook target range was approximately 1-5% anomaly prevalence; therefore, detector calibration is evaluated against this operating expectation and cross-method agreement rather than supervised classification metrics.

## 5. Data Overview
- Source referenced in notebook: `engine.csv` from a public GitHub raw URL.
- Observed shape from notebook run: `19,535 x 6`.
- Features:
  - `Engine rpm`
  - `Lub oil pressure`
  - `Fuel pressure`
  - `Coolant pressure`
  - `lub oil temp`
  - `Coolant temp`
- Data is not versioned in-repo by default; place `engine.csv` under `data/raw/`.

## 6. Methodology
1. Ingest and validate schema for the six expected numeric fields.
2. Compute distribution-based outlier flags using IQR per feature.
3. Standardize features for kernel-based detection.
4. Fit One-Class SVM and Isolation Forest with explicit hyperparameters.
5. Quantify anomaly rates per method and overlap across methods.
6. Export summary metrics to `reports/metrics_summary.json`.

## 7. Modeling Strategy and Justification
- **IQR baseline** provides transparent thresholding and interpretable feature-wise flags.
- **One-Class SVM** models nonlinear support of normal behavior in scaled space.
- **Isolation Forest** isolates anomalies via random partitioning and supports contamination-controlled operating points.
- **Two-model ensemble view (agreement analysis)** is used to reduce reliance on a single inductive bias and identify high-confidence anomalies detected by multiple approaches.

## 8. Evaluation Metrics (with rationale)
- **Anomaly count**: direct workload signal for investigation queues.
- **Anomaly rate**: aligns detector output to expected operating prevalence.
- **Cross-method overlap**: proxy confidence in absence of labels; points detected by multiple methods are stronger candidates for true anomalies.

## 9. Quantitative Results
The values below come from saved notebook outputs (not recomputed here):

- IQR (`Sample_Outlier_1`, flagged by at least 2 feature outliers): **422** anomalies (**2.16%**)
- One-Class SVM (`nu=0.026`, `gamma=0.2`): **506** anomalies (**2.6%**)
- Isolation Forest (`contamination=0.026`): **508** anomalies (**2.6%**)
- Overlap counts:
  - flagged by 1 method: **498**
  - flagged by 2 methods: **253**
  - flagged by all 3 methods: **144**
- PCA diagnostic (2 components) cumulative explained variance: **0.37**

## 10. Tradeoffs and Limitations
- No ground-truth labels, so precision/recall and business-cost curves cannot be estimated.
- Detector agreement is informative but not equivalent to causal fault validation.
- Data retrieval from remote URL introduces reproducibility risk if source changes.
- PCA visualization is diagnostic only and does not preserve full feature-space geometry.

## 11. Future Improvements
- Add data contracts and schema drift checks.
- Introduce threshold calibration against maintenance event logs when labels become available.
- Add experiment tracking for systematic hyperparameter studies.
- Add CI gates (tests, style checks, pipeline smoke run).

## 12. Reproducibility Instructions
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place the dataset at:
```bash
data/raw/engine.csv
```

Run the pipeline from project root:
```bash
python -m src.main --data-path data/raw/engine.csv --output-path reports/metrics_summary.json
```

Run tests:
```bash
pytest -q
```

## 13. Repository Structure Overview
```text
maritime-engine-anomaly-detection/
  src/
    data/
    features/
    models/
    evaluation/
    utils/
  notebooks/
  tests/
  reports/
  requirements.txt
  README.md
  .gitignore
```
