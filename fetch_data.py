"""Download the 5-minute history (all exchanges, split-adjusted) from Alpaca. Refuses to overwrite.
Needs a .env file with Alpaca keys (see .env.example). Then run check_data.py."""
import csv, pathlib, sys
import alpaca

SYMBOLS = ["T", "VZ", "TMUS", "SPY", "DIA"]
START, END = "2022-05-02", "2026-12-12"
out = pathlib.Path(__file__).parent / "data" / "alpaca_5m"
if out.exists():
    sys.exit(f"{out} already exists; move it away to download again")
got = {s: alpaca.bars([s], START, END)[s] for s in SYMBOLS}   # fetch all before writing
out.mkdir(parents=True)
for s, rows in got.items():
    with open(out / f"{s}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_et", "open", "high", "low", "close", "volume"])
        w.writerows([f"{d} {t}", o, h, l, c, v] for d, t, o, h, l, c, v in rows)
    print(s, len(rows), "bars", rows[0][0], "to", rows[-1][0])
