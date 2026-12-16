import unittest

import numpy as np
import pandas as pd

from pvsd_trial.scripts.december_metrics import choose_angles, decisions, score_choices
from pvsd_trial.scripts.december_study import DEV, REFERENCE, TEST, validate_split
from pvsd_trial.scripts.methods import STUDY, outer_splits


class EvaluationTests(unittest.TestCase):
    def test_constraints_fallback_and_ties(self):
        pv = np.array([[1, 4, 3, 2], [1, 3, 2, 4], [1, 1, 1, 1]], float)
        f = np.array([[0.6, 0.1, 0.7, 0.8], [0.1, 0.4, 0.4, 0.2], [0.5, 0.5, 0.5, 0.5]])
        choice = choose_angles(pv, f, f, "constrained")
        np.testing.assert_array_equal(choice, [2, 1, 0])

    def test_score_uses_real_outcomes_and_marks_false_pass(self):
        pv = np.array([[1, 4, 3, 2]], float)
        f = np.array([[0.8, 0.2, 0.6, 0.7]])
        p = np.array([[0.1, 0.9, 0.6, 0.7]])
        result = score_choices(pv, f, f, p, np.array([1]))
        self.assertEqual(result["pv_kWh"], 4)
        self.assertEqual(result["constraint_met_fraction"], 0)
        self.assertEqual(result["false_pass_fraction"], 1)
        self.assertTrue(np.isnan(result["feasible_pv_regret_Wh"]))

    def test_exclude_test_and_held_rooms_from_fitting(self):
        jobs, protocols = outer_splits()
        self.assertEqual((len(jobs), len(protocols)), (9, 10))
        for job in jobs:
            validate_split(job["fit_rooms"], job["held_rooms"])
        with self.assertRaises(ValueError):
            validate_split(DEV[:-1] + [TEST[0]], DEV[-1:])
        with self.assertRaises(ValueError):
            validate_split(DEV, DEV[-1:])

    def test_daylight_uses_pv_then_lower_angle_for_ties(self):
        pv = np.array([[1, 4, 3, 5], [2, 1, 2, 4]])
        udi = np.array([[0.2, 0.8, 0.8, 0.1], [1.0, 0.8, 1.0, 0.1]])
        np.testing.assert_array_equal(choose_angles(pv, udi, udi, "daylight"), [1, 0])

    def test_reject_duplicate_angle_with_complete_row_count(self):
        n = STUDY["rows_per_room"]
        data = pd.DataFrame(
            {
                "protocol": "LORO",
                "Room_ID": DEV[0],
                "DOY_1based": np.repeat(np.arange(1, 366), 48),
                "Hour": np.tile(np.repeat(np.arange(7, 19), 4), 365),
                "PVSD_Angle_deg": np.tile(STUDY["angles"], n // 4),
            }
        )
        data.loc[0, "PVSD_Angle_deg"] = 30
        with self.assertRaisesRegex(ValueError, "duplicated angle"):
            decisions(data, None)

    def test_published_protocols_and_policy_baselines(self):
        table = pd.read_csv(REFERENCE / "decision_summary.csv")
        self.assertEqual(set(table.protocol), {"LOO", "LORO", "TEST"})
        for _, group in table.groupby("protocol"):
            policy = group.set_index("policy")
            self.assertTrue(policy.index.is_unique)
            self.assertEqual(len(policy), 11)
            self.assertTrue(policy.n_hours.eq(4380).all())
            self.assertEqual(policy.loc["Oracle constrained", "avoidable_violation_hours"], 0)
            self.assertEqual(policy.loc["Oracle pv", "pv_regret_Wh"], 0)
            np.testing.assert_allclose(
                policy.pv_kWh - policy.loc["Fixed 0", "pv_kWh"],
                policy.pv_gain_vs_zero_kWh,
                atol=1e-10,
            )
        ablation = pd.read_csv(REFERENCE / "ablation_summary.csv")
        self.assertEqual(set(ablation.protocol), {"LOO", "LORO"})
        self.assertEqual(len(ablation), 24)
        self.assertTrue((ablation.worst_mae >= ablation.macro_mae).all())

    def test_pure_pv_oracle_has_zero_regret(self):
        pv = np.array([[1, 4, 3, 2], [2, 2, 2, 2]], float)
        f = np.ones_like(pv)
        c = choose_angles(pv, f, f, "pv")
        np.testing.assert_array_equal(c, [1, 0])
        self.assertEqual(score_choices(pv, f, f, f, c)["pv_regret_Wh"], 0)


if __name__ == "__main__":
    unittest.main()
