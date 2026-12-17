"""Report gaps, half days and suspicious prices in data/alpaca_5m."""
import collections, csv, pathlib

d = pathlib.Path(__file__).parent / "data" / "alpaca_5m"
full = {}
for p in sorted(d.glob("*.csv")):
    days = collections.defaultdict(list)
    for r in csv.DictReader(open(p)):
        date, time = r["time_et"].split()
        days[date].append((time, *(float(r[k]) for k in ("open", "high", "low", "close", "volume"))))
    half = [k for k, v in days.items() if v[-1][0] < "15:55"]
    full[p.stem] = {k: v for k, v in days.items() if k not in half}
    short = {k: len(v) for k, v in full[p.stem].items() if len(v) < 78}
    rows = [b for v in full[p.stem].values() for b in v]
    bad = sum(not (l <= min(o, c) and max(o, c) <= h) for _, o, h, l, c, _ in rows)
    # wick: how far the high or low sticks out beyond the bar's open and close
    wick = [(max(h / max(o, c) - 1, 1 - l / min(o, c)), k, t) for k, v in full[p.stem].items() for t, o, h, l, c, _ in v]
    closes = [full[p.stem][k][-1][4] for k in sorted(full[p.stem])]
    gap = max((abs(b / a - 1), k) for a, b, k in zip(closes, closes[1:], sorted(full[p.stem])[1:]))
    print(f"{p.stem:5} full days {len(full[p.stem])}, half days {len(half)}, days with missing bars {len(short)} "
          f"(fewest {min(short.values(), default=78)}), bad OHLC {bad}, zero volume {sum(b[5] == 0 for b in rows)}")
    print(f"      wicks over 2%: {sum(w > 0.02 for w, *_ in wick)}, largest "
          + ", ".join(f"{100*w:.1f}% {k} {t}" for w, k, t in sorted(wick, reverse=True)[:3])
          + f" | largest day change {100*gap[0]:.1f}% on {gap[1]}")
sets = {s: set(v) for s, v in full.items()}
union = set().union(*sets.values())
print("days not shared by all symbols:", {s: sorted(union - v) for s, v in sets.items() if union - v} or "none")
