# Architecture

## Repository Layout
```text
src/
  data/         # ingestion + validation
  features/     # scaling, PCA transforms
  models/       # IQR, One-Class SVM, Isolation Forest
  evaluation/   # anomaly summaries + overlap metrics
  utils/        # config defaults
notebooks/      # original analysis notebook (unchanged)
tests/          # pytest suite
reports/        # generated outputs / artifacts
```

## Pipeline Flow
1. Load and validate engine telemetry schema.
2. Generate IQR outlier flags.
3. Standardize features for SVM.
4. Train/predict with One-Class SVM and Isolation Forest.
5. Compute anomaly rates and method-overlap statistics.
6. Export summary JSON for reporting.

## Design Principles
- Reproducibility first
- Modular components
- Root-level execution
- Explicit parameterization
