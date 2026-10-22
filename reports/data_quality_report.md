# Data Quality Report

## Dataset overview

- Source: `C:\Users\ASUS\Desktop\durvesh_c5sir_task1\data\raw\ai4i+2020+predictive+maintenance+dataset\ai4i2020.csv`
- Observations: 10000
- Columns: 14
- Missing cells: 0
- Duplicate rows: 0
- UDI unique: True
- Product ID unique: True
- Native timestamp present: False

## Machine failure distribution

| Label | Count |
|---|---:|
| 0 | 9661 |
| 1 | 339 |

## Column profile

| Column | Data type | Missing | Unique |
|---|---|---:|---:|
| UDI | int64 | 0 | 10000 |
| Product ID | str | 0 | 10000 |
| Type | str | 0 | 3 |
| Air temperature [K] | float64 | 0 | 93 |
| Process temperature [K] | float64 | 0 | 82 |
| Rotational speed [rpm] | int64 | 0 | 941 |
| Torque [Nm] | float64 | 0 | 577 |
| Tool wear [min] | int64 | 0 | 246 |
| Machine failure | int64 | 0 | 2 |
| TWF | int64 | 0 | 2 |
| HDF | int64 | 0 | 2 |
| PWF | int64 | 0 | 2 |
| OSF | int64 | 0 | 2 |
| RNF | int64 | 0 | 2 |

## Limitations and follow-up checks

- This report describes the source file at profiling time.
- The original CSV is not modified.
- No native event timestamp is present; timestamp validation requires separate test fixtures.
- Statistical outliers are not automatically invalid readings.
- Measurement range limits must be justified and documented.
- Class imbalance must be considered during ML evaluation.
