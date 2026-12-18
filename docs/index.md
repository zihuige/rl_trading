---
layout: default
title: "Can Reinforcement Learning Easily Do Its Magic in Stock Market Trading?"
description: "An experiment with an AI day trader on three telecom stocks"
---

Zihui Ge ([@zihuige](https://github.com/zihuige)) · December 16, 2026

![visitors](https://api.visitorbadge.io/api/visitors?path=zihuige.github.io%2Frl_trading&label=visitors&countColor=%23263759)

**This is an experiment, not investment advice.** I'm a casual trader, not a professional, and I'm not trying to get rich with this.

## The question

For the last few years, swings of a few percent within a day have felt common. I follow a few stocks, but I can't watch the market all day. Could a simple day-trading routine take advantage of those swings?

I may never trust an AI to trade for me. But an AI could go through years of data and suggest a reasonable strategy that I then carry out myself. So the plan had two steps:

1. Train a reinforcement learning (RL) agent to make money on past data.
2. Boil its behavior down to a few rules a person can follow.

The short answer: the agent beat holding by a wide margin on the years it learned from (+57%, against +33% for holding the same amount). On the year after, it finished about 4 points ahead of holding (0%, against −4%), a thin edge that wobbles from one training length to the next. On the final test year it was gone: −7.3%, against −6.5% for holding the same amount. Working out *why* was the most useful part. Claude, my AI partner on this experiment, wrote the code and ran the studies, which I designed and reviewed.

The odds were never good. In Taiwan, [less than 1% of day traders](https://econpapers.repec.org/RePEc:eee:finmar:v:18:y:2014:i:c:p:1-24) could predictably and reliably earn abnormal returns after fees (1992–2006). In Brazil's equity futures market, [97% of those who kept day trading for more than 300 days lost money](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3423101). Among US households at a large discount broker, [those that traded most earned 11.4% a year while the market returned 17.9%](https://econpapers.repec.org/RePEc:bla:jfinan:v:55:y:2000:i:2:p:773-806) (1991–1996).

## The setup

**Stocks.** I work in telecom, so: AT&T (T), Verizon (VZ) and T-Mobile (TMUS). Each is traded separately with its own $10,000.

**A routine I could follow.** Four checks a day: before the bell, 10:00, noon and 3:30. At each one I may place a buy limit order, a sell limit order, both or neither. An order I placed stays open until the next check, where I can keep it, cancel it or replace it. Anything still open at the close is cancelled, as with a day order.

**Holdings.** Zero to three thirds of the account. Each order moves one third. No shorting, no borrowing, holding overnight is fine.

**Data.** Five-minute bars from all US exchanges, via [Alpaca](https://alpaca.markets/):

| Period | Dates | Trading days | Use |
|---|---|---|---|
| Training | May 2022 – Nov 2024 | 639 | the agent learns from these |
| Tuning | Dec 2024 – Nov 2025 | 246 | I compare versions on these |
| Test | Dec 2025 – Dec 2026 | about a year | held back, run once at the end |

**Fills.** A limit order fills only if the price trades *through* it. If the price opens beyond the limit, it fills at the open.

**What I left out.** This matters:

- **Risk.** A strategy's long-run result is often decided by a few rare, extreme events, so modeling risk is important. To keep the illustration simple, I optimize return only.
- **Costs and cash.** No fees, taxes, dividends or interest, and I ignore the rule on buying with unsettled funds.
- **Volume.** The strategy never looks at trading volume.
- **Odd days.** Half days are skipped. So is January 24, 2023, when the New York Stock Exchange [failed to run its opening auctions](https://www.marketsmedia.com/nyse-opening-auctions-technical-issue-on-january-24-2023-resolution/) and T and VZ showed wild first prices. A backtest would happily "profit" from them.

## The agent

The agent is a small neural network that scores every possible choice. It is trained with fitted Q-iteration and double-DQN targets, a close relative of the well-known DQN.

**What it sees (21 numbers):**

- which of the four checks it is, and how many thirds it holds;
- where the stock's price sits within its last 5 days, and within the previous day (0 = below everything, 1 = above everything);
- the change since yesterday's close, today's open and the last check;
- the same two "where does it sit" numbers for the other two stocks, and for the market (the S&P 500 and Dow funds, SPY and DIA);
- **three swing measures:** how wide today's price range is so far (high minus low, as a % of today's opening price; before the bell, yesterday's range), the same for the stock's last 5 days, and today's range for the market. These are things I could read off a chart in a few seconds. I deliberately left out moving averages, which a person at a screen would not compute;
- whether a buy and a sell order are open, and how far each is from the current price.

**What it chooses (25 options).** For each side, buy and sell: *keep* the open order, *no order* (which cancels an open one), or a new limit order 1¢, 0.4% or 1.2% away from the current price (which replaces an open one). I never tell it which distances suit calm or wild days. It has to find out.

**What it learns.** The score of a choice is the change in account value until the next check, minus a tiny charge for cancelling or replacing an open order, plus 0.98 times the best score at that next check:

```python
# s: situation now, a: orders chosen, r: % change in account value, s2: next check
best_next = argmax(Q(s2))                                   # pick with the current network
target    = r - 0.005 * orders_cancelled + 0.98 * Q_old(s2)[best_next]   # score with a slightly older copy
loss      = (Q(s)[a] - target) ** 2
```

The charge is 0.005% of the account, 50 cents on $10,000. It is only a nudge against fiddling with orders, and I don't deduct it from the results below.

Small orders don't move the market, so there is no need for trial-and-error exploration. History can tell me exactly what any choice would have done, as long as I know the starting situation. The one thing it can't tell me is which orders were already open, since that depends on earlier choices. So training rolls each day forward from the opening bell, from each holding level, with nothing open. At each check it replays all 25 choices and records what each one led to. Then it follows one of them, picked at random, into the next check, carrying its shares and any orders still open. Open orders in training are therefore real leftovers of earlier checks, and everything is cleared at the close.

**Two guards against fooling myself:**

- **Randomness in check times.** My check times may not be exactly 10:00, noon or 3:30. The agent trains on five copies of each day, with each of those three checks moved up to 25 minutes earlier or later.
- **Ten networks, averaged.** Each starts from different random weights, and I act on their average score.

## Results: the years it learned from

The agent trained on May 2022 – Nov 2024. Average over the three stocks, with the same $10,000 per stock:

| Strategy | Training, May 2022 – Nov 2024 |
|---|---|
| **Agent** | **+56.7%** |
| Holding the same amount the agent held, without trading | +32.5% |
| Buy and hold | +35.0% |
| Hold one third | +11.7% |
| Simple dip rule (bid 1% below, ask 1% above) | +11.4% |

The agent was about 93% invested on average and placed 1.2 orders a day per stock. It beat holding the same amount by 24 points. That's a lot.

## What it does when swings are big

Day traders care about swings, so this is the question I most wanted answered. I split the moments into thirds by how wide the day's range is so far, compared at the same check, and looked at what the agent does when nothing is open and it holds one or two thirds (so both orders are possible):

| Period | Day's swing so far | Places a sell order | Places a buy order | Sell orders placed 1¢ away | Buy orders placed 0.4% away |
|---|---|---|---|---|---|
| Training | Calm | 46% | 83% | 9% | 11% |
| | Middle | 25% | 84% | 18% | 16% |
| | Wild | 12% | 90% | 40% | 24% |
| Tuning | Calm | 40% | 79% | 16% | 13% |
| | Middle | 23% | 82% | 21% | 15% |
| | Wild | 5% | 90% | 42% | 25% |

- **It sells much less on wild days.** All ten networks do this, on the training days and on the tuning days, and so do networks trained on either half of the weeks (all four networks of the first half and two of four of the second). This is the pattern that holds up best.
- **It buys a bit more often on wild days.** 8 of 10 networks do this on the tuning year, 6 of 10 on the training years. A weak signal.
- **How deep it bids and how far it asks do not hold up.** Whether it bids deeper or asks for less on wild days changes from network to network (5 of 10 and 4 of 10 on the tuning year), and the two halves of the weeks disagree.

I did not tell it any of this. What the agent has found is a strategy that worked well in May 2022 – Nov 2024.

## Then the next year

As fund disclaimers say, **past performance does not guarantee future performance.** Here is the same strategy on December 2024 – November 2025, days it never trained on. "Shifted" is the middle result of five more random sets of check times.

| Strategy | Tuning, Dec 2024 – Nov 2025 | Shifted check times |
|---|---|---|
| **Agent** | **−0.0%** | **−0.8%** |
| Holding the same amount the agent held | −3.7% | |
| Buy and hold | −4.1% | |
| Hold one third | −1.4% | |
| Simple dip rule | +2.6% | −2.3% |

The lead over holding the same amount shrank from 24 points to about 4, and only the dip rule is ahead of it. By stock, the agent returned T +18% (buy and hold: +12%), VZ −10% (−8%), TMUS −8% (−16%). It was 92% invested and kept an open order at the next check 44% of the time, instead of replacing it.

How much to trust the 4 points? Not much. The ten networks averaged together did better than any typical single one: single networks returned −2.1% in the middle (−6.6% to +3.5%). And the tuning result moves around with how long the agent trains, as the next section shows.

**The dip rule is a lesson of its own.** At the exact check times it beats everything in this table. But 1% was the best of four distances I tried on that same year (the others returned −7.6% to +0.6%), and moving the checks by a few minutes turns its +2.6% into −2.3%. A result that depends on such choices should not be trusted.

## It memorizes

Why far ahead of holding on training, and only slightly ahead afterwards? Watch the returns as training goes on.

![Training return climbs from about 33% to 80% while tuning return bounces between about minus 4% and plus 4%](images/returns_by_step.png)

On the days it has seen, the agent keeps improving the longer it trains. On the year it hasn't seen there is nothing lasting to gain: it bounces between about −4% and +4% with no trend. The best-looking point (+4.3% at 200 steps) is not shared by the single networks, whose middle result there is −3.3%.

I chose 1,000 steps early on, by looking at tuning-year results of an earlier version, and did not move it afterwards. So even the −0.0% is not a completely clean test.

The second picture surprised me more. I compared the orders that different networks would place in the same situations, and counted how often they led to the same outcome, above what chance alone would give.

![Agreement rises to 15 points above chance for networks sharing training days, and stays between −1 and 2 for networks trained on separate days](images/agreement_by_step.png)

- **Networks trained on the same days** agree more and more. It looks as if they are converging on an answer.
- **Networks trained on different days** (alternate weeks of the training period) barely agree at all, however long they train.

So the growing agreement is shared memory of the same days, not a shared discovery. Checking only that my ten networks agreed would have misled me. At 1,000 steps they reach the same outcome 36% of the time (chance: 30%), but networks from separate halves reach it 24% of the time (chance: 25%).

In a simpler version of the agent, taking a majority vote of networks instead of averaging their scores made no difference.

This is also why RL can be superb at games and much harder here. A game has fixed rules, similar positions come up again and again, and the agent can play itself for as long as it likes. Remembering what worked *is* the skill. The market gives one history, and next year is not a replay of it.

## The gist, as a decision tree

To see what the agent actually does, I fitted a three-level decision tree to imitate its choices when nothing is open.

**Selling: almost never.** The agent places a sell order in about one moment in five. The tree says "no sell order" nearly everywhere, and agrees with the agent 80% of the time on the tuning year, about as often as never selling does (79%). Its only exception: on quiet days (the day's range so far at most about 1%), ask 1.2% above the price, if the stock's last 5 days were also calm (range at most 3.6%) and it isn't before the bell, or if they were wild and it's noon.

**Buying: bid 1¢ below the current price, with a few exceptions.** In practice that means "buy right away".

```
Bid 1¢ below the current price, except when the market is in the top third of yesterday's range:
    - if the market's range today is at most 1.15% and the stock is in the
      lower half of its last 5 days, place no buy order;
    - if the market's range today is wider, bid 0.4% below instead.
```

The buy tree matches the agent 74% of the time, against 71% for always bidding 1¢ below, so the exceptions add little. Traded on its own, the tree returned +35.9% on training and −4.6% on tuning, the same as buy and hold (+35.0% and −4.1%). The agent returned −0.0% on tuning. Whatever gave it that thin edge is not in a three-level tree.

Put in words: **buy right away and hold.** That is a reasonable thing to do, and exactly what a person who never touched the screen would have done.

Please don't read these thresholds as facts about the market. They describe what this agent did with these days.

## What else I tried

I tried many variations: a lookup table in place of the network, other order distances, a longer planning horizon, and a simpler agent whose open orders are always cancelled at the next check, with no swing measures. None was reliably better. The simpler agent returned +39.3% on training and −3.8% on tuning. The best of everything was a small lookup table, which returned +7.8% on the tuning year (+1.9% at shifted times). It was the top score out of many tries on the same year, and tables of this kind learned from separate halves of the data barely agreed. Another table is the starkest case of memorizing: +87% on training, where holding the same amount made +23%, and about 0% on the tuning year.

Some of the earlier network variations used a plain DQN rather than a double DQN. I looked at the tuning year many times while making choices, so treat its results as optimistic.

There are other ways to attack the problem that I did not compare, such as policy-gradient methods like PPO, or predicting price moves first and then choosing orders. I wouldn't expect the second to be the shortcut it sounds like. I work on time series forecasting for a living and have tried predicting the market several times without finding a silver bullet. Prices are noisy, anything easy to predict gets competed away, and a forecast that is only slightly better than a coin flip still has to survive costs and a changing market. A better predictor would feed an agent like this one, but it would not remove the problem of fooling myself. One more caveat: the three stocks share one model, and because it sees each stock's peers, it could still learn a somewhat separate habit for each.

## The test year

I ran everything once on December 2025 – December 2026 (258 trading days), with nothing changed after seeing the result:

| Strategy | Test, Dec 2025 – Dec 2026 |
|---|---|
| **Agent** | **−7.3%** (shifted check times: −5.4%) |
| Holding the same amount the agent held (93% invested) | −6.5% |
| Buy and hold | −6.9% |
| Hold one third | −2.3% |
| Decision tree, traded | −6.2% |
| Simple dip rule | +5.3% |

By stock, the agent returned T −13%, VZ +15%, TMUS −24%, almost exactly what buy and hold did (−13%, +17%, −24%).

**The agent did not beat holding.** It finished about a point behind holding the same amount, and it lost money in a year when the stocks fell. Single networks returned −5.7% in the middle (−10.7% to +5.5%), so even the spread between my ten networks was larger than any gap to holding. The thin 4-point lead on the tuning year was noise. The tree, which is basically buy and hold, did as well as the agent.

The dip rule, one line that I would have dismissed, returned +5.3%. I don't read much into that: it was the best of four distances on the tuning year, it fell apart when I moved the check times a few minutes there, and one good year does not make it a strategy. But I'm honest that it did better than the agent I spent weeks on.

## What I take from this

- **Past performance does not guarantee future performance,** and RL is very good at fitting past performance.
- **Ask an AI to check a strategy, not only to find one.** Three checks are cheap and tell you a lot: move the order times, train on separate halves of the data, and compare with holding the same amount without trading.
- **A readable version helps.** A tree will not capture everything, but it shows what you would really be doing. Here that was buying and holding.

I still find the exercise worthwhile. I did not get a money machine, and the test year said so plainly. I got a clear view of how easy it is to believe I had one.
