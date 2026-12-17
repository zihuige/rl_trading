"""Trains the agent (10 networks, 1000 steps), backtests it on the training and tuning days, measures how much the
networks agree and how that changes with training (every 100 steps, to 2000), and describes what it does by swing size.
Only the training and tuning days are used. Tracked in MLflow. usage: study.py [smoke]   (smoke: tiny, a few minutes)"""
import copy, csv, datetime, json, pathlib, statistics, sys
import mlflow
import numpy as np
import torch
import agent
import data
import evaluate as ev
import replay
from agent import ACTIONS, GAMMA, Net, averaged_q, choose, policy_for, rest_vector
from agreement import same_situation
from backtest import run, summary

SMOKE = "smoke" in sys.argv
STEPS, SEEDS, HALF_SEEDS, COPIES = 1000, 10, 4, 5     # results are reported at STEPS, fixed in advance
EVERY, LAST = 100, 2000                               # logged every 100 steps up to LAST
HERE = pathlib.Path(__file__).parent
RESULTS = HERE / "results"
WORD = ["calm", "middle", "wild"]


def order_size(d):
    """0 no order, 1 one cent away, 2 0.4% away, 3 1.2% away."""
    return 0 if d in ("keep", None) else 1 if d == "1c" else 2 if d == 0.004 else 3


def swing_groups(days):
    """The moments to describe: nothing open, holding one or two thirds (both orders possible), split into thirds by
    how wide the stock's range is so far today, compared at the same check."""
    rows = [(s, i, k, level) for s in data.TRADED for i in days for k in range(4) for level in (1, 2)]
    X = np.array([data.state(*r) + rest_vector([], 1.0) for r in rows])
    size = np.array([data.swing(*r[:3])[0] for r in rows])
    check = np.array([r[2] for r in rows])
    third = np.zeros(len(rows), int)
    for k in range(4):
        m = check == k
        third[m] = np.digitize(size[m], np.quantile(size[m], [1 / 3, 2 / 3]))
    return X, third


def describe_orders(nets, mean, std, days, label):
    """Orders by swing size, and whether the pattern holds for each network separately."""
    X, third = swing_groups(days)
    Z = (X - mean) / std

    def sizes(group):
        picks = [choose(q) for q in averaged_q(group, Z)]
        return (np.array([order_size(ACTIONS[a][0]) for a in picks]), np.array([order_size(ACTIONS[a][1]) for a in picks]))

    def stats(group):
        buy, sell = sizes(group)
        out = []
        for j in range(3):
            b, s = buy[third == j], sell[third == j]
            out.append([100 * (s > 0).mean(), 100 * (b > 0).mean(),                        # sell order, buy order placed
                        100 * ((s == 1).sum() / max((s > 0).sum(), 1)), 100 * ((b == 2).sum() / max((b > 0).sum(), 1)),
                        100 * ((b > 1).sum() / max((b > 0).sum(), 1)), 100 * ((s > 1).sum() / max((s > 0).sum(), 1))])
        return np.array(out)

    avg = stats(nets)
    print(f"\n  {label}: nothing open, holding one or two thirds, % of moments")
    print("    swing today   sell order  buy order | sells placed 1c away | buys placed 0.4% away")
    for j in range(3):
        print(f"    {WORD[j]:8}      {avg[j][0]:7.0f}  {avg[j][1]:9.0f} | {avg[j][2]:19.0f} | {avg[j][3]:19.0f}")
    singles = np.array([stats([n]) for n in nets])
    for col, text in [(0, "places a sell order"), (1, "places a buy order"), (4, "buys deeper than 1c"), (5, "sells farther than 1c")]:
        gap = singles[:, 2, col] - singles[:, 0, col]
        print(f"    {text:22} wild minus calm: averaged {avg[2][col] - avg[0][col]:+.0f} points; single networks "
              f"{gap.min():+.0f}..{gap.max():+.0f}, higher when wild in {int((gap > 0).sum())} of {len(nets)}", flush=True)


def train(S, R, N, mean, std, rows, seeds):
    """Train one network per seed on the chosen rows; returns {step: [network per seed]} every EVERY steps up to LAST."""
    a, r, n = (S, R, N) if rows.all() else (S[rows], R[rows], N[rows])
    a, n = (a - mean) / std, (n - mean) / std
    saved = {}
    for seed in seeds:
        def keep(it, net, Y):
            if it % EVERY == 0:
                saved.setdefault(it, []).append(copy.deepcopy(net))
        agent.fit(a, r, n, GAMMA, seed, LAST, keep)
        print(f"  network {seed} trained", flush=True)
    return saved


def report(nets, mean, std):
    make = lambda s: policy_for(nets, s, mean, std)
    m = ev.evaluate(make)
    ev.line("averaged agent", m)
    singles = sorted(ev.evaluate(lambda s: policy_for([n], s, mean, std))["tune_avg"] for n in nets)
    print(f"  single networks on tune: median {statistics.median(singles):+.1f}% ({singles[0]:+.1f}..{singles[-1]:+.1f})")
    moved = [ev.returns_at(make, data.shifted(1000 + j)) for j in range(5)]
    held = ev.holding_same_amount(make)
    for name in data.SETS:
        v = [r[name] for r in moved]
        invested, constant = held[name]
        print(f"  {name:5}: shifted times median {statistics.median(v):+.1f}% ({min(v):+.1f}..{max(v):+.1f}) | average invested "
              f"{100 * invested:.0f}% | holding that amount all along: {constant:+.1f}%", flush=True)
        m.update({f"{name}_shifted_median": statistics.median(v), f"{name}_constant_same_amount": constant})
    for name, days in data.SETS.items():
        pct, had, per_day = ev.kept_orders(make, days)
        print(f"  {name:5}: open orders kept at the next check {pct:.0f}% of {had}; cancelled or replaced {per_day:.2f} per stock per day", flush=True)
        m[f"{name}_kept_pct"] = pct
    return m


if __name__ == "__main__":
    mlflow.set_tracking_uri(f"sqlite:///{HERE / 'mlflow.db'}")
    mlflow.set_experiment("rl_trading")
    RESULTS.mkdir(exist_ok=True)
    if SMOKE:
        data.TRAIN, data.TUNE = range(5, 25), range(25, 35)
        data.SETS.clear()
        data.SETS.update({"train": data.TRAIN, "tune": data.TUNE})
        STEPS, SEEDS, HALF_SEEDS, COPIES, EVERY, LAST = 20, 2, 2, 2, 10, 30

    print("baselines (3-stock average, %):")
    base = {"buy and hold": ev.buy_and_hold(), "hold one third": {k: v / 3 for k, v in ev.buy_and_hold().items()}}
    for d in ["1c", 0.005, 0.01, 0.02]:
        base[f"dip rule {d if d == '1c' else format(100 * d, 'g') + '%'}"] = ev.evaluate(ev.dip_rule(d))
    for name, m in base.items():
        ev.line(name, m)

    copies = []
    for c in range(COPIES):                          # training days with the checks moved, a different way per copy
        data.use_schedule(data.shifted(c))
        copies.append(replay.replay(data.TRAIN, 1, c))
    data.use_schedule({})
    S, R, N, D = (np.concatenate(x) for x in zip(*copies))
    del copies
    St, Rt, Nt, _ = replay.replay(data.TUNE, 1, 100)
    mean, std = S.mean(0), S.std(0) + 1e-6
    print(f"\nreplay: {len(S)} training rows, {S.shape[1]} inputs, cancel cost {replay.CANCEL_COST}%", flush=True)

    full = train(S, R, N, mean, std, np.ones(len(S), bool), range(SEEDS))
    nets = full[STEPS]
    torch.save({"mean": mean, "std": std, "weights": [n.state_dict() for n in nets]}, RESULTS / "nets.pt")
    m = report(nets, mean, std)
    for name, days in data.SETS.items():
        describe_orders(nets, mean, std, days, name)

    tune_choices = lambda group: [n.scores((St - mean) / std).argmax(1) for n in group]
    pairs = [(a, b) for a in range(SEEDS) for b in range(a + 1, SEEDS)]
    c, o, oc = same_situation(tune_choices(nets), Rt, Nt, pairs)
    print(f"\n  {SEEDS} networks, tune moments: same choice {c:.0f}%, same outcome {o:.0f}% (chance {oc:.0f}%)", flush=True)
    m.update({"same_outcome": o, "same_outcome_chance": oc})

    # separate halves: networks trained on alternate weeks of the training days
    weeks = sorted({datetime.date.fromisoformat(data.DATES[i]).isocalendar()[:2] for i in data.TRAIN})
    first = np.array([weeks.index(datetime.date.fromisoformat(data.DATES[i]).isocalendar()[:2]) % 2 == 0 for i in D])
    half = [train(S, R, N, mean, std, rows, range(100 * (j + 1), 100 * (j + 1) + HALF_SEEDS)) for j, rows in enumerate((first, ~first))]
    cross = [(a, HALF_SEEDS + b) for a in range(HALF_SEEDS) for b in range(HALF_SEEDS)]
    _, o_cross, oc_cross = same_situation(tune_choices([n for g in half for n in g[STEPS]]), Rt, Nt, cross)
    print(f"  networks from separate halves, tune moments: same outcome {o_cross:.0f}% (chance {oc_cross:.0f}%), "
          f"{o_cross - oc_cross:.0f} points above chance", flush=True)
    for j, g in enumerate(half):
        describe_orders(g[STEPS], mean, std, data.TUNE, f"networks trained on half {j + 1}, tune moments")
    m.update({"halves_outcome": o_cross, "halves_chance": oc_cross})

    print("\nsteps | averaged: train, tune, tune orders/day | single networks on tune: median (range) | tune same outcome, "
          "points above chance: 10 networks / separate halves", flush=True)
    rows_out = []
    with mlflow.start_run(run_name="every 100 steps"):
        for step in sorted(full):
            group = full[step]
            a = ev.evaluate(lambda s: policy_for(group, s, mean, std))
            days = data.TUNE
            singles = [statistics.mean(summary(*run(policy_for([net], s, mean, std), data.DATA[s], days.start, days.stop))["return_%"]
                                       for s in data.TRADED) for net in group]
            _, o1, c1 = same_situation(tune_choices(group), Rt, Nt, pairs)
            _, o2, c2 = same_situation(tune_choices([n for g in half for n in g[step]]), Rt, Nt, cross)
            row = {"train": a["train_avg"], "tune": a["tune_avg"], "tune_orders_per_day": a["tune_orders_per_day"],
                   "single_tune_median": statistics.median(singles), "single_tune_min": min(singles), "single_tune_max": max(singles),
                   "same_days_above_chance": o1 - c1, "halves_above_chance": o2 - c2}
            mlflow.log_metrics(row, step=step)
            rows_out.append({"step": step, **row})
            print(f"{step:5} | {row['train']:+6.1f}% {row['tune']:+5.1f}% {row['tune_orders_per_day']:.1f} | "
                  f"{row['single_tune_median']:+5.1f}% ({min(singles):+.1f}..{max(singles):+.1f}) | {o1 - c1:+.0f} / {o2 - c2:+.0f}", flush=True)
    with open(RESULTS / "steps.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    with mlflow.start_run(run_name="agent at fixed steps"):
        mlflow.log_params({"gamma": GAMMA, "steps": STEPS, "seeds": SEEDS, "copies": COPIES, "cancel_cost": replay.CANCEL_COST,
                           "hidden": agent.HIDDEN, "distances": str(agent.DIST)})
        mlflow.log_metrics(m)
    (RESULTS / "summary.json").write_text(json.dumps(m, indent=1))
