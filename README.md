# Reinforcement learning for a casual day trader

![visitors](https://api.visitorbadge.io/api/visitors?path=github.com%2Fzihuige%2Frl_trading&label=visitors&countColor=%23263759)

An experiment, not investment advice. A small neural network (double DQN) learns when to place limit orders on three
telecom stocks (AT&T `T`, Verizon `VZ`, T-Mobile `TMUS`) at four fixed times a day. The question was whether an agent can
find a routine a person could follow, and the answer was: it does well on the days it learned from, about the same as
holding on the year after, and what it learns is mostly "buy and hold". The blog post tells the story; this repository is
the code behind it and the details a reader would want to check.

Written by Claude (AI partner) from a design by Zihui Ge, who reviewed it.

## Results (1,000 training steps, 10 networks averaged, 3-stock average)

| | Training days | Tuning year | Tuning year, shifted check times |
|---|---|---|---|
| **Agent** | +56.7% | -0.0% | -0.8% |
| Buy and hold | +35.0% | -4.1% | |
| Holding the agent's average amount (93% / 92%) | +32.5% | -3.7% | |
| Hold one third | +11.7% | -1.4% | |
| Dip rule: buy 1% below, sell 1% above | +11.4% | +2.6% | -2.3% |
| Decision tree of the agent, traded | +35.9% | -4.6% | -4.4% |

- The agent places 1.1-1.2 orders a day per stock and keeps 46% / 44% (training / tuning) of its open orders at the next check.
  Single networks on the tuning year: median -2.1% (-6.6% to +3.5%).
- Training return keeps climbing with more steps (+33% at 100 steps, +80% at 2,000); tuning return bounces between about
  -4% and +4% with no trend. Networks trained on the same days agree more and more (15 points above chance at 2,000 steps;
  +6 at 1,000); networks trained on separate halves of the weeks stay at -1 to +2 points. Memorizing, not discovering.
- When swings are big, it places far fewer sell orders (tuning: 40% / 23% / 5% of calm / middle / wild moments, all ten
  networks; the halves agree in direction, 4 of 4 and 2 of 4). It buys a bit more often on wild days (8 of 10 networks).
  Depth of bids and distance of asks do not hold up.
- Reference outputs of the run behind these numbers are in `reference_results/` (an earlier run that used made-up open
  orders is in `reference_results_made_up_orders/`). Test year (run once, `results/test_year_run.txt`): agent -7.3% (shifted -5.4%), holding the agent's amount (93%) -6.5%, buy and hold -6.9%, hold one third -2.3%, tree -6.2%, dip rule +5.3%.


## Quick start

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt     # Python 3.9+; torch, scikit-learn, mlflow, matplotlib
cp .env.example .env            # add Alpaca market-data keys (only needed to download data)
.venv/bin/python fetch_data.py  # 5-minute bars into data/alpaca_5m (SIP feed, split-adjusted)
.venv/bin/python check_data.py  # gaps, half days, suspicious prices
.venv/bin/python -m unittest discover -s tests -t .
.venv/bin/python study.py smoke # a few seconds end to end; the numbers mean nothing
.venv/bin/python study.py       # the real run, roughly one to two hours on 8 cores / 8 GB (rough figure); prints everything
.venv/bin/python trees.py       # decision trees of the agent, traded as a rule
.venv/bin/python figures.py     # the two figures, from results/ (or: figures.py reference_results)
```

`mlflow ui --backend-store-uri sqlite:///mlflow.db` shows the tracked runs.

| File | What it does |
|---|---|
| `backtest.py` | Backtester for one stock: order fills on 5-minute bars, account, `run()` over days |
| `data.py` | Loads data; train / tune / test split; check times (can be moved); the agent's 17 inputs |
| `agent.py` | The 25 choices, the network, double-DQN `fit()`, `choose()`, the policy |
| `replay.py` | Counterfactual replay: reward and next situation of every choice at every past check |
| `evaluate.py` | Backtests and baselines (buy and hold, hold a third, dip rule) |
| `agreement.py` | "Do two networks behave the same?" measure, with its chance level |
| `study.py` | The experiment: training, results, agreement, swing description, every-100-steps table |
| `trees.py` | Decision trees imitating the agent; trades them as a rule |
| `figures.py` | The two figures |
| `run_test.py` | The test year. Guarded: needs `--confirm`, and refuses to run twice |
| `tests/` | 25 tests: fills, no look-ahead, choice rule, double-DQN target, order plans |

## The setup

**Data.** Five-minute bars from all US exchanges (Alpaca SIP), split-adjusted, regular hours. Train: 639 days, May 2022 to
Nov 2024. Tune: 246 days, Dec 2024 to Nov 2025. Test: Dec 2025 to 2026-12-11, only touched by `run_test.py`. Half days are
skipped, and so is 2023-01-24, when the NYSE opening auctions failed and T and VZ showed wild first prices. Inputs also use
SPY and DIA (the market).

**The trader.** Each stock is traded on its own with $10,000. Four checks a day: before the bell (09:30), 10:00, noon and
15:30. Holdings are 0 to 3 thirds of the account, long only, no borrowing, overnight allowed. At each check the agent may
place a buy and a sell limit order of one third each. An order stays open until the next check, where it can be kept,
cancelled or replaced. Everything is cancelled at the close.

**Fills.** A limit fills only if the price trades *through* it (touching is not enough). A gap past the limit fills at the
open. Within a bar, sells fill before buys. Zero-volume bars fill nothing. No fees, taxes, dividends or interest. Volume is
never an input.

**Inputs (21).** Check (one-hot, 4); where the stock's price sits within its last 5 days and within yesterday (0 to 1);
change since yesterday's close, today's open and the last check; the same two "where it sits" numbers for the other two
stocks and for the market; holding (0 to 1); three swing measures (today's high-minus-low range so far as % of today's
open, before the bell yesterday's; the same over the last 5 days; the market's range today); whether a buy and a sell
order are open and how far each is from the price. Only prices from before the check are used (`tests/test_no_lookahead.py`).

**Choices (25).** Per side: keep the open order, no order (cancels), or a new order 1 cent, 0.4% or 1.2% from the price
(replacing any open one). An order that cannot happen (buying when full, selling when empty) is dropped.

**Reward and learning.** For every past check, every holding level and every choice, `replay.py` runs the backtester and
records the change in account value (%) until the next check and the next situation. A small cost (0.005% of the account,
50 cents on $10,000) is subtracted per open order cancelled or replaced, in training only. History cannot say which orders
were open, so each day is rolled forward from the bell from each holding level with nothing open: at each check all 25
choices are replayed, then one random choice is followed, carrying its holding and still-open orders to the next check
(orders are cleared at the close). Fitted Q-iteration with double-DQN targets: target = reward + 0.98 x
(score of the next situation's best choice), where the *current* network picks the choice and a copy refreshed every 50
steps scores it. One full-batch Adam step per training step (lr 3e-3, weight decay 1e-3 on weights). Network: 2 x 16 tanh.

| Setting | Value |
|---|---|
| Training steps | 1,000 (reported); logged every 100 up to 2,000 |
| Networks | 10 (seeds 0-9), scores averaged; choice = highest average score |
| Discount | 0.98 |
| Shifted check times | 5 copies of every training day with 10:00, noon, 15:30 moved by up to +-25 min (seeds 0-4); evaluated on 5 other schedules (seeds 1000-1004) |
| Separate halves | 4 networks each on alternate weeks of the training days (seeds 100-103, 200-203) |
| Open-order draws | 1 per moment and holding level |
| Rows | 153,360 per training run |

**Agreement.** Two networks "agree" at a situation if their choices give the same reward and next situation (different
choice labels can mean the same thing, e.g. an order that never fills). Chance: shuffle one network's choices across
situations and recount. Only networks trained on separate halves of the data give an honest measure; networks sharing the
training days share their memory of it. Caveat: this chance level ignores habits tied to the holding level or time of day,
which a stricter chance (shuffling within holding level and check) shows account for about half of the 1,000-step gap on an
earlier version of the agent. The rising trend survived it.

**Decision trees.** Depth 3, fitted on the training days at the usual times to the averaged agent's buy and sell choices
when nothing is open (`results/tree_data_*.csv` holds the inputs and choices). Traded as a rule that cancels and re-places
at every check.

## Verification

- 29 unit tests (fills, no look-ahead including with moved check times, the double-DQN target really differs from a plain
  DQN target, order plans).
- Compared with the original exploratory code (kept outside this repository): replay inputs, rewards and next situations
  are bit-identical, and one network trained for 80 steps has identical weights. With the earlier made-up-open-orders
  replay, the original run's saved networks backtested with this code gave the same returns (+46.4% / -3.9%) and trees.
  The numbers above come from a full `study.py` run with the forward-rolling replay (new code, tests for it in
  `tests/test_replay.py`).
- One deliberate difference: `agreement.same_situation` now seeds its own shuffle, so chance levels no longer depend on the
  order of calls (differences are in the decimals).

## What is not here

The blog also mentions many variations tried in the exploratory code: lookup tables in place of the network (best +7.8% on
the tuning year, +1.9% shifted, with separate halves barely agreeing; one memorized to +87% on training and about 0% on
tuning), a simpler agent whose orders are always cancelled at the next check (+39.3% / -3.8% / -4.8%), majority vote
instead of averaging (no difference), other order distances and discounts. They are not reproduced by this code. Some of
those network variations used a plain DQN (a target network, with the current network also scoring its own pick) rather than
the double DQN used here.

## Cautions

- The tuning year was looked at many times while making choices; treat its results as optimistic. The choice of 1,000 steps
  came from tuning-year results of an earlier version of the agent.
- The 1% dip rule was the best of four distances tried on the tuning year (1c: -7.6%, 0.5%: -3.4%, 1%: +2.6%, 2%: +0.6%).
- Only return is optimized. Long-run results are often decided by a few rare extreme events, so a real strategy needs risk
  modeling that this does not have.
- Three stocks share one model; because each sees its peers it could still learn a separate habit per stock.
- Data is from Alpaca; check their terms before sharing data or anything derived from it. `data/`, `results/`, `.env`
  and MLflow files are git-ignored.

## The test year

Decide first, then run once: `python run_test.py --confirm` writes `results/test_year_run.txt` (agent, trees, baselines at
usual and shifted times) and refuses to run again while that file exists.
