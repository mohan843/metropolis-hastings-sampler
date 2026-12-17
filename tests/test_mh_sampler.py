import unittest

from mh_sampler import metropolis_hastings, normal_log_density, summarize


class MetropolisHastingsTests(unittest.TestCase):
    def test_sampler_is_deterministic_and_tracks_target(self):
        target = normal_log_density(3.0, 1.0)
        first, rate = metropolis_hastings(target, proposal_std=1.0, samples=1500, burn_in=200, seed=4)
        second, _ = metropolis_hastings(target, proposal_std=1.0, samples=1500, burn_in=200, seed=4)
        self.assertEqual(first, second)
        self.assertTrue(0.0 < rate < 1.0)
        self.assertAlmostEqual(sum(first) / len(first), 3.0, delta=0.2)

    def test_summary(self):
        summary = summarize([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(summary["mean"], 2.5)
        self.assertGreater(summary["std"], 0)
        self.assertLess(summary["q025"], summary["q975"])

    def test_validation(self):
        with self.assertRaises(ValueError): metropolis_hastings(normal_log_density(0, 1), proposal_std=0)
        with self.assertRaises(ValueError): metropolis_hastings(normal_log_density(0, 1), samples=0)
        with self.assertRaises(ValueError): normal_log_density(0, 0)
        with self.assertRaises(ValueError): summarize([])


if __name__ == "__main__": unittest.main()
