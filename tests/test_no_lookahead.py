"""The agent's inputs must not change when every price from the check onwards is changed."""
import unittest
import data
from backtest import Bar, CHECKS


class NoLookAhead(unittest.TestCase):
    def inputs(self, i, k):
        return [(data.features(s, i, k), data.swing(s, i, k)) for s in data.TRADED]

    def test_inputs_ignore_the_future(self):
        original = {s: dict(days) for s, days in data.DATA.items()}
        for i in (data.TRAIN.start + 3, data.TUNE.start):
            for k, check in enumerate(CHECKS):
                before = self.inputs(i, k)
                for sym, days in data.DATA.items():
                    for j, date in enumerate(data.DATES):
                        if j >= i:
                            days[date] = [b if j == i and b.time < check else
                                          Bar(b.time, b.open * 3, b.high * 5, b.low / 5, b.close * 2, b.volume)
                                          for b in original[sym][date]]
                after = self.inputs(i, k)
                for sym in data.DATA:
                    data.DATA[sym].update(original[sym])
                self.assertEqual(before, after, f"day {i}, check {check}")

    def test_inputs_ignore_the_future_with_moved_checks(self):
        data.use_schedule(data.shifted(3))
        try:
            i = data.TUNE.start + 5
            for k in range(4):
                a = data.state("T", i, k, 1)
                original = dict(data.DATA["T"])
                cutoff = data.times_of(i)[k]
                data.DATA["T"][data.DATES[i]] = [b if b.time < cutoff else Bar(b.time, 1, 1, 1, 1, 1) for b in original[data.DATES[i]]]
                data._CACHE.clear()
                self.assertEqual(a, data.state("T", i, k, 1))
                data.DATA["T"].update(original)
                data._CACHE.clear()
        finally:
            data.use_schedule({})


if __name__ == "__main__":
    unittest.main()
