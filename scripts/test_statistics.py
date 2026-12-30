"""Focused regression checks for the statistical extension."""
import copy
import itertools
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_statistical_experiment import (
    POLICIES, KEYS, holm_adjust, block_sign_flip, validate_trials, analyze)

class StatisticsTests(unittest.TestCase):
    def test_exact_sign_flips_against_independent_enumeration(self):
        for d in [np.array([1.,2.,3.]), np.array([1.,-2.,0.,.5]), np.zeros(3),
                  np.array([.1,-.1])]:
            values = [abs(np.dot(signs,d)) for signs in itertools.product([-1,1], repeat=len(d))]
            expected = np.mean(np.asarray(values) >= abs(d.sum()) - 1e-12)
            actual, mode, _ = block_sign_flip(d, np.random.default_rng(1))
            self.assertEqual(mode,"exact")
            self.assertAlmostEqual(actual, expected)
    def test_holm_and_permutation_equivariance(self):
        p = np.array([.01,.04,.03])
        np.testing.assert_allclose(holm_adjust(p), [.03,.06,.06])
        order = [2,0,1]
        np.testing.assert_allclose(holm_adjust(p[order]), holm_adjust(p)[order])
        self.assertTrue(np.all(holm_adjust([.7,.8,.9]) == 1))
    def make_fixture(self):
        episodes = pd.DataFrame([
            dict(sequence="S1",target_id=1,start_frame=1,end_frame=10),
            dict(sequence="S1",target_id=1,start_frame=21,end_frame=30),
            dict(sequence="S2",target_id=2,start_frame=1,end_frame=10)])
        records = []
        for e in episodes.to_dict("records"):
            for seed in [0,1]:
                for policy in POLICIES:
                    records.append(dict(**e,seed=seed,policy=policy,
                        mission_success=int(e["sequence"]=="S1"),
                        energy_j=10. if e["sequence"]=="S1" else 40.))
        return pd.DataFrame(records), episodes, dict(seeds=[0,1], included_sequences=["S1","S2"])
    def test_full_trial_keys_preserve_repeated_targets(self):
        frame, manifest, protocol = self.make_fixture()
        validate_trials(frame, protocol, manifest)
        with self.assertRaises(ValueError):
            validate_trials(frame.iloc[:-1], protocol, manifest)
        with self.assertRaises(ValueError):
            validate_trials(pd.concat([frame,frame.iloc[:1]]),protocol,manifest)
        bad = frame.copy()
        bad.loc[0,"mission_success"] = 2
        with self.assertRaises(ValueError):
            validate_trials(bad,protocol,manifest)
    def test_cluster_weights_pairing_and_determinism(self):
        frame, _, _ = self.make_fixture()
        summary, comparisons, _, _ = analyze(frame, 1000, 123)
        np.testing.assert_allclose(summary.success_rate_pct, 200/3)
        np.testing.assert_allclose(summary.energy_mean_j, 20.)
        np.testing.assert_allclose(comparisons[["effect","ci_low","ci_high"]],0.)
        np.testing.assert_allclose(comparisons.p_holm_6,1.)
        # Whole-sequence draws, unlike a binomial/trial bootstrap, reach pure S1 / pure S2.
        np.testing.assert_allclose(summary.success_ci_low_pct,0.)
        np.testing.assert_allclose(summary.success_ci_high_pct,100.)
        shuffled = frame.sample(frac=1,random_state=14)
        again, cmp_again, _, _ = analyze(shuffled,1000,123)
        pd.testing.assert_frame_equal(summary,again)
        pd.testing.assert_frame_equal(comparisons,cmp_again)
    def test_direction_and_multiple_outcomes(self):
        frame, _, _ = self.make_fixture()
        ours = frame.policy == POLICIES[0]
        frame.loc[ours,"mission_success"] = 1
        frame.loc[ours,"energy_j"] -= 5
        _, comparisons, _, _ = analyze(frame,1000,123)
        np.testing.assert_allclose(comparisons.loc[comparisons.metric=="success","effect"],100/3)
        np.testing.assert_allclose(comparisons.loc[comparisons.metric=="energy","effect"],-5)
        self.assertEqual(len(comparisons),6)

if __name__ == "__main__":
    unittest.main(verbosity=2)
