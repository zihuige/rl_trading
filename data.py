"""Data and inputs: 5-minute bars for the three traded stocks and the two market funds, the train / tune / test split,
the check times (which can be moved), and the numbers the agent sees at each check.
Everything here uses only prices from before the check."""
import statistics
import numpy as np
from backtest import CHECKS, HISTORY_DAYS, LEVELS, load_days

TRADED = ["T", "VZ", "TMUS"]
MARKET = ["SPY", "DIA"]
HALF_DAYS = ["2022-11-25", "2023-07-03", "2023-11-24", "2024-07-03", "2024-11-29", "2024-12-24",
             "2025-07-03", "2025-11-28", "2025-12-24", "2026-11-27"]
BAD_DAYS = ["2023-01-24"]                       # the NYSE opening auctions failed; faulty opening prices

DATA = {s: load_days(s, "alpaca_5m", set(HALF_DAYS + BAD_DAYS)) for s in TRADED + MARKET}
DATES = list(DATA["T"])
assert all(list(v) == DATES for v in DATA.values()), "symbols cover different days"

_tune = sum(d < "2024-12-01" for d in DATES)
_test = sum(d < "2025-12-01" for d in DATES)
TRAIN = range(HISTORY_DAYS, _tune)              # May 2022 - Nov 2024
TUNE = range(_tune, _test)                      # Dec 2024 - Nov 2025
TEST = range(_test, len(DATES))                 # Dec 2025 - Dec 2026: only run_test.py touches it
SETS = {"train": TRAIN, "tune": TUNE}

SCHEDULE = {}              # {date: 4 check times} for days whose checks are moved
_CACHE = {}


def use_schedule(schedule):
    """Move the checks of some days (empty dict: usual times) and forget the inputs worked out for the old times."""
    SCHEDULE.clear()
    SCHEDULE.update(schedule)
    _CACHE.clear()


def shifted(seed):
    """Random check times for every day: 10:00, noon and 3:30 each moved by up to 25 minutes (steps of 5)."""
    g = np.random.default_rng(seed)
    move = lambda t, m: "%02d:%02d" % divmod(int(t[:2]) * 60 + int(t[3:]) + m, 60)
    return {d: [CHECKS[0]] + [move(t, 5 * int(g.integers(-5, 6))) for t in CHECKS[1:]] for d in DATES}


def times_of(i):
    return SCHEDULE.get(DATES[i], CHECKS)


def close(sym, i):
    return DATA[sym][DATES[i]][-1].close


def price(sym, i, k):
    """Last price known at check k of day i (before the bell: yesterday's close)."""
    seen = [b for b in DATA[sym][DATES[i]] if b.time < times_of(i)[k]]
    return seen[-1].close if seen else close(sym, i - 1)


def percentile(sym, i, k, n):
    """Where the current price sits (0 to 1) among the 5-minute closes of the n days before day i."""
    p = price(sym, i, k)
    past = [b.close for d in DATES[i - n:i] for b in DATA[sym][d]]
    return (sum(c < p for c in past) + 0.5 * sum(c == p for c in past)) / len(past)


def features(sym, i, k):
    """13 numbers, everything but the holding and the swing."""
    p = price(sym, i, k)
    today_open = DATA[sym][DATES[i]][0].open if k else p      # not known before the bell
    last = price(sym, i, k - 1) if k else price(sym, i - 1, 3)
    change = lambda ref: 100 * (p - ref) / today_open        # % of the open (before the bell: of the last close)
    group = lambda names, n: statistics.mean(percentile(s, i, k, n) for s in names)
    peers = [s for s in TRADED if s != sym]
    return [*(float(k == j) for j in range(4)),
            percentile(sym, i, k, 5), percentile(sym, i, k, 1),
            change(close(sym, i - 1)), change(today_open), change(last),
            group(peers, 5), group(peers, 1), group(MARKET, 5), group(MARKET, 1)]


def span(bars):
    """High-to-low range as % of the first bar's open."""
    return 100 * (max(b.high for b in bars) - min(b.low for b in bars)) / bars[0].open


def today_range(sym, i, k):
    """Range so far today; before the bell, yesterday's range."""
    seen = [b for b in DATA[sym][DATES[i]] if b.time < times_of(i)[k]]
    return span(seen or DATA[sym][DATES[i - 1]])


def swing(sym, i, k):
    """[this stock's range today, its range over the last 5 days, the market's range today]."""
    five = [b for d in DATES[i - 5:i] for b in DATA[sym][d]]
    return [today_range(sym, i, k), span(five), statistics.mean(today_range(s, i, k) for s in MARKET)]


def state(sym, i, k, level):
    """The 17 numbers: 13 features, the holding (level / 3) and 3 swing measures."""
    if (sym, i, k) not in _CACHE:
        _CACHE[sym, i, k] = (features(sym, i, k), swing(sym, i, k))
    base, wide = _CACHE[sym, i, k]
    return base + [level / LEVELS] + wide
