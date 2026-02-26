# Reproducibility

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data Placement
Put dataset at:
```text
data/raw/engine.csv
```

## Run
```bash
python -m src.main --data-path data/raw/engine.csv --output-path reports/metrics_summary.json
```

## Tests
```bash
pytest -q
```

## Notes
- Isolation Forest uses explicit `random_state` for deterministic runs.
- Notebook is preserved unchanged in `/notebooks`.
