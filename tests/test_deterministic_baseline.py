import unittest
import math

from src.rules.deterministic_baseline import evaluate_observation


def normal_observation():
    return {
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 100,
    }


class TestDeterministicBaseline(unittest.TestCase):
    def test_normal_observation_not_flagged(self):
        result = evaluate_observation(normal_observation())
        self.assertFalse(result["screening_flag"])
        self.assertFalse(result["human_review_required"])

    def test_torque_threshold_triggers_rule(self):
        row = normal_observation()
        row["Torque [Nm]"] = 50.0

        result = evaluate_observation(row)

        self.assertIn("SCR_TORQUE_HIGH", result["triggered_rules"])
        self.assertTrue(result["human_review_required"])

    def test_torque_threshold_is_inclusive_at_boundary(self):
        row = normal_observation()
        row["Torque [Nm]"] = 49.99
        self.assertNotIn("SCR_TORQUE_HIGH", evaluate_observation(row)["triggered_rules"])
        row["Torque [Nm]"] = 50.0
        self.assertIn("SCR_TORQUE_HIGH", evaluate_observation(row)["triggered_rules"])

    def test_wear_threshold_is_inclusive_at_boundary(self):
        row = normal_observation()
        row["Tool wear [min]"] = 199.99
        self.assertNotIn("SCR_TOOL_WEAR_HIGH", evaluate_observation(row)["triggered_rules"])
        row["Tool wear [min]"] = 200.0
        result = evaluate_observation(row)
        self.assertIn("SCR_TOOL_WEAR_HIGH", result["triggered_rules"])
        self.assertTrue(result["human_review_required"])

    def test_nonpositive_temperature_requires_review(self):
        row = normal_observation()
        row["Air temperature [K]"] = 0.0
        result = evaluate_observation(row)
        self.assertIn("DQ_INVALID_NONPOSITIVE", result["triggered_rules"])
        self.assertTrue(result["human_review_required"])

    def test_missing_measurement_requires_review(self):
        row = normal_observation()
        row["Air temperature [K]"] = None

        result = evaluate_observation(row)

        self.assertIn(
            "DQ_MISSING_OR_MALFORMED",
            result["triggered_rules"],
        )
        self.assertTrue(result["human_review_required"])

    def test_invalid_negative_torque(self):
        row = normal_observation()
        row["Torque [Nm]"] = -1.0

        result = evaluate_observation(row)

        self.assertIn("DQ_INVALID_NEGATIVE", result["triggered_rules"])
        self.assertTrue(result["human_review_required"])

    def test_nonfinite_threshold_measurement_requires_review_without_screening(self):
        row = normal_observation()
        row["Torque [Nm]"] = math.inf

        result = evaluate_observation(row)

        self.assertIn("DQ_INVALID_NONFINITE", result["triggered_rules"])
        self.assertNotIn("SCR_TORQUE_HIGH", result["triggered_rules"])
        self.assertTrue(result["human_review_required"])


if __name__ == "__main__":
    unittest.main()
