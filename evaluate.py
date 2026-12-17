"""Backtests of a policy, and the baselines it is compared with. A policy factory is make(symbol) -> policy(obs)."""
import statistics
import agent
import data
from backtest import LEVELS, Order, Plan, run, summary


def evaluate(make, sets=None):
    """Per period: 3-stock average return (%), worst drop, orders per stock per day; plus the return per stock."""
    out = {}
    for name, days in (sets or data.SETS).items():
        r = {s: summary(*run(make(s), data.DATA[s], days.start, days.stop)) for s in data.TRADED}
        out.update({f"{name}_{s}": r[s]["return_%"] for s in data.TRADED})
        out[f"{name}_avg"] = statistics.mean(r[s]["return_%"] for s in data.TRADED)
        out[f"{name}_drop"] = statistics.mean(r[s]["max_drawdown_%"] for s in data.TRADED)
        out[f"{name}_orders_per_day"] = statistics.mean(r[s]["orders"] for s in data.TRADED) / len(days)
    return out


def line(name, m, sets=None):
    print(f"  {name:22}" + " | ".join(
        f" {p}: {m[p + '_avg']:+7.1f}% (" + " ".join(f"{s} {m[p + '_' + s]:+.0f}" for s in data.TRADED) + ")"
        + (f" drop {m[p + '_drop']:.0f} orders/day {m[p + '_orders_per_day']:.1f}" if p + "_drop" in m else "")
        for p in (sets or data.SETS)), flush=True)


def returns_at(make, schedule, sets=None):
    """3-stock average return (%) per period when the checks follow `schedule`."""
    data.use_schedule(schedule)
    out = {n: statistics.mean(summary(*run(make(s), data.DATA[s], d.start, d.stop, schedule))["return_%"] for s in data.TRADED)
           for n, d in (sets or data.SETS).items()}
    data.use_schedule({})
    return out


def holding_same_amount(make, sets=None):
    """Per period: the average share of the account invested, and what holding that share all along would have returned."""
    out = {}
    for name, d in (sets or data.SETS).items():
        shares, constant = [], []
        for s in data.TRADED:
            share = summary(*run(make(s), data.DATA[s], d.start, d.stop))["avg_holding_%"] / 100
            shares.append(share)
            constant.append(share * 100 * (data.close(s, d.stop - 1) / data.DATA[s][data.DATES[d.start]][0].open - 1))
        out[name] = (statistics.mean(shares), statistics.mean(constant))
    return out


def buy_and_hold(sets=None):
    """Return (%) of buying at the first day's open and holding, per stock and averaged. Zero is full, so 'hold one
    third' is a third of this."""
    out = {}
    for n, d in (sets or data.SETS).items():
        for s in data.TRADED:
            out[f"{n}_{s}"] = 100 * (data.close(s, d.stop - 1) / data.DATA[s][data.DATES[d.start]][0].open - 1)
        out[f"{n}_avg"] = statistics.mean(out[f"{n}_{s}"] for s in data.TRADED)
    return out


def dip_rule(distance):
    """Every check: a buy order and a sell order this far below and above the price ("1c" or a fraction like 0.01)."""
    def make(sym):
        def policy(obs):
            orders = []
            if obs.level < LEVELS:
                orders.append(Order("buy", 1, agent.limit_for("buy", distance, obs.price)))
            if obs.level > 0:
                orders.append(Order("sell", 1, agent.limit_for("sell", distance, obs.price)))
            return Plan(tuple(orders))
        return policy
    return make


def kept_orders(make, days):
    """How often an open order is kept at the next check, and how many are cancelled or replaced per stock per day."""
    had = kept = cancelled = 0
    for s in data.TRADED:
        policy = make(s)

        def record(obs):
            nonlocal had, kept, cancelled
            plan = policy(obs)
            for side, _ in obs.resting:
                had += 1
                kept += side in plan.keep
                cancelled += side not in plan.keep
            return plan
        run(record, data.DATA[s], days.start, days.stop)
    return 100 * kept / max(had, 1), had, cancelled / len(data.TRADED) / len(days)
