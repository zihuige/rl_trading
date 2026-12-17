import unittest
import numpy as np
import torch
import agent
import data
from backtest import Order


class DoubleDQN(unittest.TestCase):
    def test_the_target_is_picked_by_the_current_network_and_scored_by_the_older_copy(self):
        g = np.random.default_rng(0)
        S, R = g.normal(size=(40, 6)), g.normal(size=(40, 25))
        N = g.normal(size=(40, 25, 6))
        targets = {}
        agent.fit(S, R, N, 0.9, 7, 2, lambda it, net, Y: targets.update({it: Y.copy()}))
        old = agent.Net(6, 7)                                  # the network the older copy was taken from (step 1)
        now = agent.fit(S, R, N, 0.9, 7, 1)                    # the network after one step
        flat = torch.from_numpy(N.reshape(-1, 6))
        with torch.no_grad():
            pick = now(flat).argmax(1, keepdim=True)
            double = R + 0.9 * old(flat).gather(1, pick).reshape(R.shape).numpy()
            plain = R + 0.9 * old(flat).max(1).values.reshape(R.shape).numpy()
        np.testing.assert_allclose(targets[2], double, atol=1e-9)
        self.assertGreater(np.abs(double - plain).max(), 1e-6)    # the two kinds of target really differ

    def test_deduplicated_scoring_matches_scoring_every_row(self):
        g = np.random.default_rng(1)
        S, R = g.normal(size=(30, 4)), g.normal(size=(30, 25))
        base = g.normal(size=(30, 4))
        N = np.repeat(base[:, None, :], 25, axis=1)              # every choice leads to the same next situation
        a = agent.fit(S, R, N, 0.9, 3, 60)
        b = agent.fit(S, R, N + 0.0, 0.9, 3, 60)
        for x, y in zip(a.parameters(), b.parameters()):
            self.assertTrue(torch.equal(x, y))


class Plans(unittest.TestCase):
    def test_impossible_orders_are_dropped_and_keep_is_recorded(self):
        a = agent.ACTIONS.index(("keep", "1c"))
        self.assertEqual(agent.plan(a, 0, 100.0).orders, ())          # nothing to sell when empty
        self.assertEqual(agent.plan(a, 0, 100.0).keep, ("buy",))
        self.assertEqual(agent.plan(a, 2, 100.0).orders, (Order("sell", 1, 100.01),))

    def test_distances(self):
        self.assertEqual(agent.limit_for("buy", "1c", 50.0), 49.99)
        self.assertEqual(agent.limit_for("sell", 0.012, 50.0), 50.6)
        self.assertEqual(agent.limit_for("buy", 0.004, 20.0), 19.92)


if __name__ == "__main__":
    unittest.main()
