"""A readable version of the agent: depth-3 decision trees that imitate its buy and sell choices when nothing is open,
fitted on the training days at the usual check times, then traded as a rule. Needs results/nets.pt from study.py.
Writes the tree inputs and the agent's choices to results/tree_data_{train,tune}.csv. Train and tune days only."""
import csv, pathlib, statistics
import numpy as np
import torch
from sklearn.tree import DecisionTreeClassifier, export_text
import agent
import data
import evaluate as ev
from agent import Net, averaged_q, choose, rest_vector
from backtest import CHECKS, LEVELS, Order, Plan

RESULTS = pathlib.Path(__file__).parent / "results"
NAMES = ["before_bell", "at_10", "at_noon", "at_330", "stock_5d", "stock_1d", "change_from_close", "change_from_open",
         "change_since_last_check", "peers_5d", "peers_1d", "market_5d", "market_1d", "holding",
         "swing_today", "swing_5d", "market_swing_today"]
LABEL = {"keep": "no order", None: "no order", "1c": "1c", 0.004: "0.4%", 0.012: "1.2%"}
DISTANCE = {"1c": "1c", "0.4%": 0.004, "1.2%": 0.012}
HOLDING = NAMES.index("holding")


def load_nets(path=RESULTS / "nets.pt"):
    saved = torch.load(path, weights_only=False)
    nets = []
    for weights in saved["weights"]:
        net = Net(len(saved["mean"]), 0)
        net.load_state_dict(weights)
        nets.append(net)
    return nets, saved["mean"], saved["std"]


def situations(nets, mean, std, days, path=None):
    """Every check of `days` at every holding level with nothing open: the 17 inputs and the averaged agent's buy and
    sell choice ('no order', '1c', '0.4%' or '1.2%'). Optionally written to a CSV."""
    keys = [(s, i, k, l) for s in data.TRADED for i in days for k in range(4) for l in range(LEVELS + 1)]
    X = np.array([data.state(*key) + rest_vector([], 1.0) for key in keys])
    picks = [agent.ACTIONS[choose(q)] for q in averaged_q(nets, (X - mean) / std)]
    buy = np.array([LABEL[b] for b, _ in picks])
    sell = np.array([LABEL[s] for _, s in picks])
    X = X[:, :len(NAMES)]
    if path:
        RESULTS.mkdir(exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["stock", "date", "check", "thirds_held", *NAMES, "agent_buy", "agent_sell"])
            for (s, i, k, l), x, b, a in zip(keys, X, buy, sell):
                w.writerow([s, data.DATES[i], CHECKS[k], l, *x.tolist(), b, a])
    return X, {"buy": buy, "sell": sell}


def fit_trees(nets, mean, std, report=True):
    """Trees fitted on the training days; prints how often they agree with the agent on train and tune days."""
    sets = {name: situations(nets, mean, std, days, RESULTS / f"tree_data_{name}.csv" if report else None)
            for name, days in data.SETS.items()}
    trees = {}
    for side in ("buy", "sell"):
        possible = lambda X: X[:, HOLDING] < 1 if side == "buy" else X[:, HOLDING] > 0
        Xt, yt = sets["train"][0], sets["train"][1][side]
        trees[side] = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xt[possible(Xt)], yt[possible(Xt)])
        common = max(set(yt[possible(Xt)]), key=list(yt[possible(Xt)]).count)
        if report:
            agree = []
            for name, (Xs, ys) in sets.items():
                ok = possible(Xs)
                agree.append(f"{name} {100 * trees[side].score(Xs[ok], ys[side][ok]):.0f}% "
                             f"(always '{common}': {100 * np.mean(ys[side][ok] == common):.0f}%)")
            print(f"\n{side.upper()} tree agrees with the agent: {', '.join(agree)}")
            print(export_text(trees[side], feature_names=NAMES))
    return trees


def tree_policy(trees):
    """Trade the trees: at every check cancel what is open and place the orders the trees say."""
    def make(sym):
        def policy(obs):
            i, k = data.DATES.index(obs.date), CHECKS.index(obs.check)
            x = np.array([data.state(sym, i, k, obs.level)])
            orders = []
            for side in agent.SIDES:
                label = trees[side].predict(x)[0]
                if label != "no order" and (obs.level < LEVELS if side == "buy" else obs.level > 0):
                    orders.append(Order(side, 1, agent.limit_for(side, DISTANCE[label], obs.price)))
            return Plan(tuple(orders), ())
        return policy
    return make


def trade_trees(trees, sets=None):
    """Prints the trees' returns at the usual and at shifted check times; returns the usual-times numbers."""
    make = tree_policy(trees)
    m = ev.evaluate(make, sets)
    ev.line("tree", m, sets)
    moved = [ev.returns_at(make, data.shifted(1000 + j), sets) for j in range(5)]
    held = ev.holding_same_amount(make, sets)
    for name in (sets or data.SETS):
        v = [r[name] for r in moved]
        print(f"  tree {name:5}: shifted times median {statistics.median(v):+.1f}% ({min(v):+.1f}..{max(v):+.1f}) | invested "
              f"{100 * held[name][0]:.0f}% | holding that amount all along: {held[name][1]:+.1f}%")
    return m


if __name__ == "__main__":
    nets, mean, std = load_nets()
    trade_trees(fit_trees(nets, mean, std))
