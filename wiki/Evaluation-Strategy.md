# Evaluation Strategy

## Core Metrics
- **Anomaly count**: operational review workload signal
- **Anomaly rate**: output calibration to expected anomaly budget
- **Method overlap**: confidence proxy without labels

## Rationale
With no ground-truth fault labels, classical supervised metrics (precision/recall/F1) are not directly estimable. Cross-method agreement and stable anomaly rates are used as practical evaluation anchors.
