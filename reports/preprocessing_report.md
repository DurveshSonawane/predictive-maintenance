# Phase 2 Preprocessing Design

## Feature and target selection

The model input allowlist contains `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, and `Tool wear [min]`. The target is `Machine failure` and is returned separately from the input features.

`UDI` and `Product ID` are excluded as identifiers. `TWF`, `HDF`, `PWF`, `OSF`, and `RNF` are excluded because they describe failure modes and could leak information related to the target. The module selects only the six allowlisted features, even if the source dataframe includes other columns.

## Pipeline behavior

`src/preprocessing.py` validates the required feature and target columns and accepts target labels only when they are nonmissing binary values `0` and `1`. It does not remove rows or outliers and does not mutate the input dataframe.

The module creates a scikit-learn `Pipeline` containing a `ColumnTransformer`. The `Type` column uses `OneHotEncoder(handle_unknown="ignore")`; the five sensor measurements use `StandardScaler`. With all three types represented at fit time, transformation produces eight columns: three encoded type columns and five scaled sensor columns. The encoded width follows categories observed during fit.

The builder returns an unfitted pipeline. The next phase must fit it using training features only, then use that fitted object to transform validation or test data. This phase does not create data splits, train a model, or calculate performance metrics.

## Limitations

- Scaling parameters and category vocabulary are learned from the rows passed to `fit`; fitting on the full dataset would leak information across a later evaluation split.
- Categories absent during fit have no learned one-hot column; unknown categories are ignored safely during transform.
- Missing sensor values are not imputed. This module does not drop rows, remove outliers, or encode handling assumptions for them.
- The source data has no native timestamp, so this module does not provide time-based splitting.
- Standard scaling and one-hot encoding are preprocessing choices, not evidence of improved model performance.

Focused tests are defined in `tests/test_preprocessing.py`. Test results are recorded outside this design document after the requested test run.
