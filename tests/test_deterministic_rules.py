from src.rules.deterministic_baseline import evaluate_observation


def observation():
    return {
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 100,
    }


def test_missing_measurement_is_detected_by_rule_engine():
    row = observation()
    row["Process temperature [K]"] = None

    result = evaluate_observation(row)

    assert "DQ_MISSING_OR_MALFORMED" in result["triggered_rules"]
    assert result["human_review_required"] is True


def test_positive_measurement_boundary_is_valid():
    row = observation()
    row["Air temperature [K]"] = 0.0
    invalid = evaluate_observation(row)
    assert "DQ_INVALID_NONPOSITIVE" in invalid["triggered_rules"]

    row["Air temperature [K]"] = 0.001
    valid = evaluate_observation(row)
    assert "DQ_INVALID_NONPOSITIVE" not in valid["triggered_rules"]


def test_missing_measurement_key_is_detected_by_rule_engine():
    row = observation()
    del row["Torque [Nm]"]

    result = evaluate_observation(row)

    assert "DQ_MISSING_OR_MALFORMED" in result["triggered_rules"]
    assert result["human_review_required"] is True


def test_torque_threshold_boundary_uses_project_rule():
    row = observation()
    row["Torque [Nm]"] = 49.99
    assert "SCR_TORQUE_HIGH" not in evaluate_observation(row)["triggered_rules"]

    row["Torque [Nm]"] = 50.0
    result = evaluate_observation(row)
    assert "SCR_TORQUE_HIGH" in result["triggered_rules"]
    assert result["human_review_required"] is True


def test_triggered_screening_rules_require_human_review():
    row = observation()
    row["Tool wear [min]"] = 200

    result = evaluate_observation(row)

    assert "SCR_TOOL_WEAR_HIGH" in result["triggered_rules"]
    assert result["human_review_required"] is True
