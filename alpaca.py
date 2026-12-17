"""Minimal Alpaca historical-bars client. Keys are read from .env and never printed."""
import datetime as dt, json, pathlib, urllib.error, urllib.parse, urllib.request
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")


def keys():
    env = {}
    for line in (pathlib.Path(__file__).parent / ".env").read_text().splitlines():
        line = line.strip().removeprefix("export ")
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip("\"'")
    return {"APCA-API-KEY-ID": env["APCA_API_KEY_ID"], "APCA-API-SECRET-KEY": env["APCA_API_SECRET_KEY"]}


def bars(symbols, start, end, feed="sip"):
    """{symbol: [(date, time_et, open, high, low, close, volume)]}, regular hours, split-adjusted."""
    query = {"symbols": ",".join(symbols), "timeframe": "5Min", "start": start, "end": end,
             "feed": feed, "adjustment": "split", "limit": 10000}
    out, token, head = {s: [] for s in symbols}, None, keys()
    while True:
        url = "https://data.alpaca.markets/v2/stocks/bars?" + urllib.parse.urlencode(
            {**query, **({"page_token": token} if token else {})})
        with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=60) as r:
            page = json.load(r)
        for s, rows in (page.get("bars") or {}).items():
            for b in rows:
                t = dt.datetime.fromisoformat(b["t"].replace("Z", "+00:00")).astimezone(NY)
                if "09:30" <= t.strftime("%H:%M") < "16:00":
                    out[s].append((t.strftime("%Y-%m-%d"), t.strftime("%H:%M"),
                                   b["o"], b["h"], b["l"], b["c"], b["v"]))
        token = page.get("next_page_token")
        if not token:
            return out
