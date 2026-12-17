import unittest
import numpy as np
from agent import ACTIONS, choose


def scores(**by_choice):
    q = np.zeros(len(ACTIONS)) - 1
    index = {"none": (None, None), "buy": ("1c", None), "both": ("1c", 0.012), "keep": ("keep", "keep")}
    for name, value in by_choice.items():
        q[ACTIONS.index(index[name])] = value
    return q


class Choose(unittest.TestCase):
    def test_takes_the_highest_score(self):
        self.assertEqual(ACTIONS[choose(scores(none=0.50, buy=0.51, both=0.52))], ("1c", 0.012))

    def test_exact_tie_takes_fewer_orders(self):
        self.assertEqual(ACTIONS[choose(scores(none=0.5, buy=0.5, both=0.5))], (None, None))
        self.assertEqual(ACTIONS[choose(scores(keep=0.5, both=0.5))], ("keep", "keep"))


if __name__ == "__main__":
    unittest.main()
