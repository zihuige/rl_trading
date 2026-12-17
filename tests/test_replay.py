import unittest
import numpy as np
import agent
import data
import replay


class ForwardRolling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.S, cls.R, cls.N, cls.D = replay.replay(range(data.TUNE.start, data.TUNE.start + 3), 2, 0)

    def test_one_row_per_check_level_and_path(self):
        self.assertEqual(len(self.S), 3 * 3 * 4 * 2 * 4)             # stocks x days x levels x paths x checks

    def test_nothing_is_open_before_the_bell(self):
        bell = self.S[:, 0] == 1.0                                    # the before-the-bell input
        self.assertTrue(bell.any())
        self.assertTrue((self.S[bell][:, -agent.REST_FEATURES:] == 0).all())

    def test_each_check_starts_from_a_situation_the_previous_check_led_to(self):
        for r in range(len(self.S)):
            if r % 4:                                                 # rows of a path are consecutive: checks 0..3
                self.assertTrue(any(np.allclose(self.S[r], n) for n in self.N[r - 1]), f"row {r}")

    def test_open_orders_are_on_the_far_side_of_the_price_and_close_after_the_last_check(self):
        open_buy, buy_gap = self.S[:, -4], self.S[:, -3]
        open_sell, sell_gap = self.S[:, -2], self.S[:, -1]
        self.assertTrue((buy_gap[open_buy == 1] > 0).all())           # a buy order rests below the price
        self.assertTrue((sell_gap[open_sell == 1] > 0).all())         # a sell order rests above it
        last = np.arange(len(self.S)) % 4 == 3
        self.assertTrue((self.N[last][:, :, -agent.REST_FEATURES:] == 0).all())   # nothing carries over the night


if __name__ == "__main__":
    unittest.main()
