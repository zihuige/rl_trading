"""THE TEST YEAR (Dec 2025 - Dec 2026). Run once, after every choice is final; nothing here can be tuned afterwards.
Backtests the saved networks (results/nets.pt), the decision trees fitted on the training days, and the baselines.
usage: run_test.py --confirm      (refuses to run a second time while results/test_year_run.txt exists)"""
import pathlib, statistics, sys
import data
import evaluate as ev
import trees
from agent import policy_for

RESULTS = pathlib.Path(__file__).parent / "results"
DONE = RESULTS / "test_year_run.txt"


class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, text):
        for f in self.files:
            f.write(text)

    def flush(self):
        for f in self.files:
            f.flush()


if __name__ == "__main__":
    if "--confirm" not in sys.argv:
        sys.exit("This runs the test year, which can be looked at only once. Run: run_test.py --confirm")
    if DONE.exists():
        sys.exit(f"The test year has already been run (see {DONE}). Move that file away only if you accept the consequences.")
    sets = {"test": data.TEST}
    with open(DONE, "w") as log:
        sys.stdout = Tee(sys.__stdout__, log)
        print(f"test year: {data.DATES[data.TEST.start]} to {data.DATES[data.TEST.stop - 1]} ({len(data.TEST)} days)")
        nets, mean, std = trees.load_nets()
        make = lambda s: policy_for(nets, s, mean, std)
        m = ev.evaluate(make, sets)
        ev.line("agent (10 networks)", m, sets)
        singles = sorted(ev.evaluate(lambda s: policy_for([n], s, mean, std), sets)["test_avg"] for n in nets)
        print(f"  single networks: median {statistics.median(singles):+.1f}% ({singles[0]:+.1f}..{singles[-1]:+.1f})")
        moved = [ev.returns_at(make, data.shifted(1000 + j), sets)["test"] for j in range(5)]
        invested, constant = ev.holding_same_amount(make, sets)["test"]
        print(f"  shifted times median {statistics.median(moved):+.1f}% ({min(moved):+.1f}..{max(moved):+.1f}) | average invested "
              f"{100 * invested:.0f}% | holding that amount all along: {constant:+.1f}%")
        pct, had, per_day = ev.kept_orders(make, data.TEST)
        print(f"  open orders kept at the next check {pct:.0f}% of {had}")
        trees.trade_trees(trees.fit_trees(nets, mean, std, report=False), sets)
        hold = ev.buy_and_hold(sets)
        ev.line("buy and hold", hold, sets)
        ev.line("hold one third", {k: v / 3 for k, v in hold.items()}, sets)
        ev.line("dip rule 1%", ev.evaluate(ev.dip_rule(0.01), sets), sets)
        sys.stdout = sys.__stdout__
    print(f"written to {DONE}")
