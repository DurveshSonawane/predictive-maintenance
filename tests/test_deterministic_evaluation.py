import pandas as pd
import pytest

from src.evaluation.evaluate_baseline import validated_labels


def test_evaluator_rejects_shuffled_prediction_rows():
    data = pd.DataFrame({"UDI": [11, 12], "Machine failure": [0, 1]})
    predictions = pd.DataFrame({"source_udi": [12, 11], "screening_flag": [True, False]})

    with pytest.raises(ValueError, match="UDI values or order"):
        validated_labels(data, predictions)


def test_evaluator_rejects_nonbinary_screening_flags():
    data = pd.DataFrame({"UDI": [11, 12], "Machine failure": [0, 1]})
    predictions = pd.DataFrame({"source_udi": [11, 12], "screening_flag": [False, 2]})

    with pytest.raises(ValueError, match="only boolean or binary"):
        validated_labels(data, predictions)


def test_evaluator_accepts_aligned_predictions():
    data = pd.DataFrame({"UDI": [11, 12], "Machine failure": [0, 1]})
    predictions = pd.DataFrame({"source_udi": [11, 12], "screening_flag": [False, True]})

    y_true, y_pred = validated_labels(data, predictions)

    assert y_true.tolist() == [0, 1]
    assert y_pred.tolist() == [0, 1]
