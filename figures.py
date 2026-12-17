"""The two figures of the write-up, from results/steps.csv and results/summary.json (written by study.py).
usage: figures.py [results folder]    e.g. figures.py reference_results"""
import csv, json, pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).parent
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


SOURCE = HERE / (sys.argv[1] if len(sys.argv) > 1 else "results")      # or reference_results


def rows(name):
    with open(SOURCE / name) as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def chart(file, title, ylabel, x, series, note=None):
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=160)
    for label, y, color in series:
        ax.plot(x, y, color=color, lw=2, label=label)
        ax.annotate(f"{y[-1]:+.0f}", (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.axvline(1000, color=MUTED, lw=1, ls="--")
    ax.annotate("1,000 steps (used)", (1000, 1), xycoords=("data", "axes fraction"), xytext=(4, -10), textcoords="offset points",
                color=MUTED, fontsize=8)
    ax.axhline(0, color=MUTED, lw=1)
    if note:
        label, value = note
        ax.axhline(value, color=MUTED, lw=1, ls=":")
        ax.annotate(label, (1150, value), xytext=(0, -11), textcoords="offset points", color=MUTED, fontsize=8)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel("training steps", color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left", bbox_to_anchor=(0, -0.15), ncol=2)
    fig.tight_layout()
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / file)


if __name__ == "__main__":
    r = rows("steps.csv")
    held = json.loads((SOURCE / "summary.json").read_text())["tune_constant_same_amount"]   # the dotted line
    chart("returns_by_step.png", "Return of the 10 averaged networks", "return, %", [v["step"] for v in r],
          [("training days", [v["train"] for v in r], BLUE), ("tuning year", [v["tune"] for v in r], ORANGE)],
          ("holding the same amount, tuning year", held))
    chart("agreement_by_step.png", "Do networks reach the same outcome? (tuning year)", "points above chance", [v["step"] for v in r],
          [("10 networks, same training days", [v["same_days_above_chance"] for v in r], BLUE),
           ("networks from separate halves of the weeks", [v["halves_above_chance"] for v in r], ORANGE)])
