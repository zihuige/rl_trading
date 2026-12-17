"""Backtester for one stock: limit orders set at four daily checks, filled on 5-minute bars.
No fees, no dividends; a limit fills only if the price trades through it (a gap past it fills at the open)."""
import collections, csv, pathlib, statistics

DATA = pathlib.Path(__file__).parent / "data"      # data/<source>/<symbol>.csv
CHECKS = ["09:30", "10:00", "12:00", "15:30"]  # 09:30 = orders placed before the bell
LEVELS = 3             # holding levels 0..3; orders move the level one or more steps
HISTORY_DAYS = 5           # days of history before the first traded day

Bar = collections.namedtuple("Bar", "time open high low close volume")
# side: "buy" / "sell"; chunks: 1..3; limit: price (all orders are limit orders)
Order = collections.namedtuple("Order", "side chunks limit")
# Orders for one window. keep: sides ("buy"/"sell") whose resting order from before stays; a side that is
# neither kept nor in orders is cancelled, and an order in orders replaces the resting one on its side.
Plan = collections.namedtuple("Plan", "orders keep", defaults=((), ()))


def load_days(symbol, source="alpaca_5m", skip=()):
    """Full trading days as {date: [bars]}; half days and dates in `skip` are left out."""
    days = collections.defaultdict(list)
    with open(DATA / source / f"{symbol}.csv") as f:
        for r in csv.DictReader(f):
            date, time = r["time_et"].split()
            if date in skip or time >= "16:00" or not r["close"]:   # closing stamp or empty bar
                continue
            days[date].append(Bar(time, *(float(r[k]) for k in ("open", "high", "low", "close")),
                                  int(r["volume"])))
    return {d: b for d, b in sorted(days.items()) if b[-1].time >= "15:55"}


class Account:
    def __init__(self, cash=10_000.0):
        self.cash, self.shares, self.trades = cash, 0.0, []
        self.level = 0        # changes only when an order fills
        self.submitted = 0    # orders placed, filled or not
        self.resting = []     # orders still open after the last window (a day order ends at the close)

    def value(self, price):
        return self.cash + self.shares * price

    def weight(self, price):
        return self.shares * price / self.value(price)

    def _trade(self, when, side, qty, price):
        sign = 1 if side == "buy" else -1
        self.shares += sign * qty
        self.cash -= sign * qty * price
        self.trades.append((when, side, round(qty, 4), round(price, 4)))

    def run_window(self, date, bars, plan):
        """Fill one window's orders. Each order fills at most once, then the window ends."""
        self.submitted += len(plan.orders)
        pending = [o for o in self.resting if o.side in plan.keep] + list(plan.orders)
        self.resting = pending
        if not bars:
            return
        for bar in bars:
            if bar.volume == 0:               # no trading reported: no fills
                continue
            when = f"{date} {bar.time}"
            # Sells before buys, so shares bought in this bar are not sold in it.
            for order in sorted(pending, key=lambda o: o.side != "sell"):
                price = self._fill_price(order, bar)
                if price is None:
                    continue
                pending.remove(order)
                # With L levels held: a buy of one level spends cash / (3 - L),
                # a sell of one level sells shares / L. So level 3 is all in and 0 all out.
                if order.side == "sell":
                    steps = min(order.chunks, self.level)
                    if not steps:
                        continue
                    qty = self.shares * steps / self.level
                    self.level -= steps
                else:
                    steps = min(order.chunks, LEVELS - self.level)
                    if not steps:
                        continue
                    qty = self.cash * steps / (LEVELS - self.level) / price
                    self.level += steps
                self._trade(when, order.side, qty, price)

    @staticmethod
    def _fill_price(order, bar):
        # A limit fills only if the price goes through it; a gap past it fills at the open.
        if order.side == "buy" and bar.low < order.limit:
            return min(bar.open, order.limit)
        if order.side == "sell" and bar.high > order.limit:
            return max(bar.open, order.limit)
        return None


# What a strategy may see at a check: nothing from the current window onwards.
# resting: ((side, limit), ...) orders still open from an earlier check the same day.
Obs = collections.namedtuple("Obs", "date check price level weight today resting", defaults=((),))


def run(policy, days, start=HISTORY_DAYS, end=None, schedule=None):
    """Run policy(obs) -> Plan over days[start:end]. Returns account and daily results.
    schedule: {date: 4 check times} for days whose checks are moved; obs.check keeps the usual name."""
    dates = list(days)
    acct, daily = Account(), []
    for i in range(start, len(dates) if end is None else end):
        date, bars = dates[i], days[dates[i]]
        acct.resting = []                  # day orders: nothing carries over the night
        for k, check in enumerate(CHECKS):
            times = schedule.get(date, CHECKS) if schedule else CHECKS
            seen = [b for b in bars if b.time < times[k]]
            price = seen[-1].close if seen else days[dates[i - 1]][-1].close
            until = times[k + 1] if k + 1 < len(times) else "16:00"
            obs = Obs(date, check, price, acct.level, acct.weight(price), tuple(seen),
                      tuple((o.side, o.limit) for o in acct.resting))
            acct.run_window(date, [b for b in bars if times[k] <= b.time < until], policy(obs))
        close = bars[-1].close
        daily.append((date, acct.value(close), acct.weight(close)))
    return acct, daily


def summary(acct, daily, start_value=10_000.0):
    peak, drawdown = start_value, 0.0
    for _, v, _ in daily:
        peak = max(peak, v)
        drawdown = max(drawdown, 1 - v / peak)
    return {"return_%": 100 * (daily[-1][1] / start_value - 1), "max_drawdown_%": 100 * drawdown,
            "avg_holding_%": 100 * statistics.mean(w for *_, w in daily), "orders": acct.submitted, "fills": len(acct.trades)}
