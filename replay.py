"""The replay that training learns from. At every past check, for every holding level and every one of the 25 choices,
the backtester says what the choice would have done: its reward and the next situation. Days are rolled forward from the
bell, so the orders open at a check are the leftovers of earlier checks that day."""
import numpy as np
import data
from agent import ACTIONS, plan, rest_vector
from backtest import Account, LEVELS, Order

CANCEL_COST = 0.005       # training reward only: % of the account per open order cancelled or replaced


def replay(days, paths, seed):
    """States, rewards of all choices, next states, and the day of every row.

    Every day is rolled forward from the bell, starting at each holding level with nothing open. At each check all 25
    choices are replayed (reward = % change in account value until the next check, minus CANCEL_COST for each open order
    not kept; plus the next situation). Then ONE choice, picked at random, is actually followed: its holding and its
    still-open orders are what the next check starts from. So the open orders in a situation are real leftovers of
    earlier checks that day. Orders expire at the close. `paths` random paths per day and starting level."""
    g = np.random.default_rng(seed)
    S, R, N, D = [], [], [], []
    for sym in data.TRADED:
        for i in days:
            checks = []
            for k in range(4):
                p = data.price(sym, i, k)
                after = data.close(sym, i) if k == 3 else data.price(sym, i, k + 1)
                nxt = (i + 1, 0) if k == 3 else (i, k + 1)
                times = [*data.times_of(i), "16:00"]
                bars = [b for b in data.DATA[sym][data.DATES[i]] if times[k] <= b.time < times[k + 1]]
                checks.append((p, after, bars, [data.state(sym, *nxt, h) for h in range(LEVELS + 1)]))
            for start in range(LEVELS + 1):
                for _ in range(paths):
                    level, resting = start, []
                    for k, (p, after, bars, following) in enumerate(checks):
                        rewards, nexts, outcomes = [], [], []
                        for a in range(len(ACTIONS)):
                            acct = Account()
                            acct.level, acct.shares = level, level / LEVELS * 10_000 / p
                            acct.cash = 10_000 - acct.shares * p
                            acct.resting = [Order(s, 1, limit) for s, limit in resting]
                            choice = plan(a, level, p)
                            acct.run_window(data.DATES[i], bars, choice)
                            dropped = sum(side not in choice.keep for side, _ in resting)
                            rewards.append(100 * (acct.value(after) / 10_000 - 1) - CANCEL_COST * dropped)
                            left = [] if k == 3 else [(o.side, o.limit) for o in acct.resting]    # day orders end at the close
                            nexts.append(following[acct.level] + rest_vector(left, after))
                            outcomes.append((acct.level, left))
                        S.append(data.state(sym, i, k, level) + rest_vector(resting, p)); R.append(rewards); N.append(nexts); D.append(i)
                        level, resting = outcomes[int(g.integers(len(ACTIONS)))]      # the path follows one random choice
    return np.array(S), np.array(R), np.array(N), np.array(D)
