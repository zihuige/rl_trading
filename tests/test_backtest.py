import unittest
from backtest import Account, Bar, Order, Plan


def bar(o, h, l, c, v=100, t="10:00"):
    return Bar(t, o, h, l, c, v)


def fill(plan, *bars, shares=0.0, cash=10_000.0, level=0):
    a = Account(cash)
    a.shares, a.level = shares, level
    a.run_window("d", list(bars), plan)
    return a


class Fills(unittest.TestCase):
    def test_touching_a_limit_does_not_fill(self):
        self.assertEqual(fill(Plan((Order("buy", 1, 99),)), bar(100, 101, 99, 100)).trades, [])

    def test_trading_through_fills_at_limit(self):
        a = fill(Plan((Order("buy", 1, 99),)), bar(100, 101, 98, 100))
        self.assertEqual(a.trades[0][3], 99)
        self.assertAlmostEqual(a.cash, 10_000 * 2 / 3)

    def test_gap_fills_at_open(self):
        self.assertEqual(fill(Plan((Order("buy", 1, 99),)), bar(97, 98, 96, 97)).trades[0][3], 97)

    def test_order_fills_once(self):
        b = bar(100, 101, 98, 100)
        self.assertEqual(len(fill(Plan((Order("buy", 1, 99),)), b, b).trades), 1)

    def test_no_fill_without_volume(self):
        self.assertEqual(fill(Plan((Order("buy", 1, 99),)), bar(100, 101, 98, 100, v=0)).trades, [])

    def test_no_borrowing(self):
        a = fill(Plan((Order("buy", 3, 101),)), bar(100, 100, 100, 100), cash=1000)
        self.assertAlmostEqual(a.cash, 0)

    def test_no_short_selling(self):
        self.assertEqual(fill(Plan((Order("sell", 1, 99),)), bar(100, 101, 99, 100)).trades, [])

    def test_last_chunk_sells_all(self):
        a = fill(Plan((Order("sell", 1, 101),)), bar(100, 102, 100, 101), shares=21, cash=8000, level=1)
        self.assertEqual(a.shares, 0)

    def test_buy_and_sell_can_both_wait(self):
        plan = Plan((Order("buy", 1, 99), Order("sell", 1, 101)))
        a = fill(plan, bar(100, 102, 100, 101), bar(101, 101, 98, 99), shares=50, cash=5000, level=1)
        self.assertEqual([t[1] for t in a.trades], ["sell", "buy"])

    def test_buys_split_the_remaining_cash(self):
        for level, share in [(0, 1 / 3), (1, 1 / 2), (2, 1)]:
            a = fill(Plan((Order("buy", 1, 101),)), bar(100, 100, 100, 100), cash=900, level=level)
            self.assertAlmostEqual(a.cash, 900 * (1 - share))
            self.assertEqual(a.level, level + 1)

    def test_sells_split_the_remaining_shares(self):
        for level, share in [(3, 1 / 3), (2, 1 / 2), (1, 1)]:
            a = fill(Plan((Order("sell", 1, 99),)), bar(100, 100, 100, 100), shares=6, cash=0, level=level)
            self.assertAlmostEqual(a.shares, 6 * (1 - share))
            self.assertEqual(a.level, level - 1)



class RestingOrders(unittest.TestCase):
    def two_windows(self, second, first_bar=bar(100, 101, 100, 100), second_bar=bar(100, 100, 98, 99)):
        a = Account()
        a.run_window("d", [first_bar], Plan((Order("buy", 1, 99),)))
        a.run_window("d", [second_bar], second)
        return a

    def test_kept_order_fills_in_a_later_window(self):
        self.assertEqual(len(self.two_windows(Plan(keep=("buy",))).trades), 1)

    def test_order_not_kept_is_cancelled(self):
        self.assertEqual(self.two_windows(Plan()).trades, [])

    def test_new_order_replaces_the_resting_one_on_its_side(self):
        a = self.two_windows(Plan((Order("buy", 1, 97),)))
        self.assertEqual(a.trades, [])
        self.assertEqual(a.resting, [Order("buy", 1, 97)])

    def test_keeping_one_side_does_not_keep_the_other(self):
        a = Account()
        a.shares, a.level = 10, 1
        a.run_window("d", [bar(100, 100, 100, 100)], Plan((Order("buy", 1, 99), Order("sell", 1, 101))))
        a.run_window("d", [bar(100, 102, 98, 100)], Plan(keep=("sell",)))
        self.assertEqual([t[1] for t in a.trades], ["sell"])

    def test_filled_order_does_not_rest(self):
        a = Account()
        a.run_window("d", [bar(100, 101, 98, 100)], Plan((Order("buy", 1, 99),)))
        self.assertEqual(a.resting, [])

    def test_keeping_is_not_a_new_order(self):
        self.assertEqual(self.two_windows(Plan(keep=("buy",))).submitted, 1)


if __name__ == "__main__":
    unittest.main()
