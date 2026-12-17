"""The agent: the choices, the network, double-DQN fitted Q-iteration, and the policy that turns scores into orders."""
import copy
import numpy as np
import torch
from torch import nn
from backtest import CHECKS, LEVELS, Order, Plan
import data

torch.set_num_threads(1)                      # the network is tiny; threads only slow it down

HIDDEN, GAMMA = 16, 0.98
# Per side: keep the open order, no order (cancels an open one), or a new order this far from the price.
DIST = ["keep", None, "1c", 0.004, 0.012]
SIDES = ("buy", "sell")
ACTIONS = [(b, s) for b in DIST for s in DIST]                 # (buy choice, sell choice): 25
N_ORDERS = [sum(d not in ("keep", None) for d in a) for a in ACTIONS]
REST_FEATURES = 4                              # [buy open, % below the price, sell open, % above the price]


def limit_for(side, d, p):
    off = 0.01 if d == "1c" else max(p * d, 0.01)
    return round(p - off if side == "buy" else p + off, 2)


def plan(action, level, p):
    """The orders for a choice. Impossible orders (buying when full, selling when empty) are dropped."""
    orders, keep = [], []
    for side, d in zip(SIDES, ACTIONS[action]):
        if d == "keep":
            keep.append(side)
        elif d is not None and (level < LEVELS if side == "buy" else level > 0):
            orders.append(Order(side, 1, limit_for(side, d, p)))
    return Plan(tuple(orders), tuple(keep))


def rest_vector(resting, p):
    """[buy open, % below the price, sell open, % above the price] for open orders given as (side, limit)."""
    out = []
    for side in SIDES:
        limits = [limit for s, limit in resting if s == side]
        out += [1.0, 100 * ((p - limits[0]) if side == "buy" else (limits[0] - p)) / p] if limits else [0.0, 0.0]
    return out


def choose(q):
    """The highest score; an exact tie goes to the choice with fewer new orders."""
    best = np.flatnonzero(q >= q.max())
    return int(min(best, key=lambda a: (N_ORDERS[a], -q[a])))


class Net(nn.Module):
    """Inputs -> two tanh layers -> one score per choice."""

    def __init__(self, n_in, seed, hidden=HIDDEN):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                  nn.Linear(hidden, len(ACTIONS))).double()
        g = np.random.default_rng(seed)          # initial weights depend only on the seed
        with torch.no_grad():
            for layer in self.body[::2]:
                n_from, n_to = layer.in_features, layer.out_features
                layer.weight.copy_(torch.from_numpy(g.normal(0, 1 / n_from ** 0.5, (n_from, n_to)).T))
                layer.bias.zero_()

    def forward(self, x):
        return self.body(x)

    def scores(self, x):
        """numpy in, numpy out, without gradients."""
        with torch.no_grad():
            return self(torch.from_numpy(np.asarray(x, dtype=np.float64))).numpy()


def fit(S, R, N, gamma, seed, steps, on_step=None, lr=3e-3, decay=1e-3):
    """Fitted Q-iteration with double-DQN targets. S: situations, R: reward of every choice, N: next situation after
    every choice. One gradient step on all rows per step. The target of a choice is its reward plus gamma times the
    score of the next situation's best choice, where the CURRENT network picks the best choice and a copy refreshed
    every 50 steps scores it. on_step(step, net, targets) follows every step."""
    net = Net(S.shape[1], seed)
    S, R, N = (torch.from_numpy(a) for a in (S, R, N))
    # Many choices lead to the same next situation, so score each distinct one only once.
    nxt, where = torch.unique(N.reshape(-1, N.shape[-1]), dim=0, return_inverse=True)
    layers = net.body[::2]
    adam = torch.optim.Adam([{"params": [l.weight for l in layers], "weight_decay": decay},
                             {"params": [l.bias for l in layers]}], lr=lr)
    for it in range(1, steps + 1):
        with torch.no_grad():
            if it % 50 == 1:
                older = copy.deepcopy(net)(nxt)
            pick = net(nxt).argmax(1, keepdim=True)
            Y = R + gamma * older.gather(1, pick)[where, 0].reshape(R.shape)
        adam.zero_grad()
        ((net(S) - Y) ** 2).sum().div(5 * len(S)).backward()
        adam.step()
        if on_step:
            on_step(it, net, Y.numpy())
    return net


def averaged_q(nets, X):
    """The scores of several networks, averaged."""
    return np.mean([n.scores(X) for n in nets], axis=0)


def policy_for(nets, sym, mean, std):
    """A policy for backtest.run: the networks' average score picks the orders."""
    def policy(obs):
        i, k = data.DATES.index(obs.date), CHECKS.index(obs.check)
        x = (np.array(data.state(sym, i, k, obs.level) + rest_vector(obs.resting, obs.price)) - mean) / std
        return plan(choose(averaged_q(nets, x[None])[0]), obs.level, obs.price)
    return policy
