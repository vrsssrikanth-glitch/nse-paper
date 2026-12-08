"""
Quality audit of live sessions.  Run in the folder that contains live_runs/:
    python audit_live.py
Writes live_runs/audit.csv and prints one row per session folder.

Rule suggested for the paper (fix it BEFORE looking at alignment results):
  include a session if  coverage >= 90%  and  late_batches == 0  (or only short ones)
  and the session was produced by the background monitor (has status.json).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

LIVE = Path("live_runs")
BARS_PER_SESSION = 75          # 09:15 to 15:25 start times at 5-minute bars
rows = []
for d in sorted(p for p in LIVE.iterdir() if p.is_dir() and p.name.startswith("live_")):
    cyc = pd.read_csv(d / "cycles.csv") if (d / "cycles.csv").exists() else pd.DataFrame()
    if cyc.empty:
        rows.append({"session": d.name, "bars": 0, "verdict": "no data"})
        continue
    ts = pd.to_datetime(cyc["ts"], utc=True).dt.tz_convert("Asia/Kolkata")
    full = pd.date_range(ts.min(), ts.max(), freq="5min", tz="Asia/Kolkata")
    missing = len(full.difference(pd.DatetimeIndex(ts)))
    # bars processed in one poll share the same fetch time: a batch larger than 1 is a catch-up after a gap
    batch = cyc.groupby("fetch_ms").size() if "fetch_ms" in cyc else pd.Series(dtype=int)
    late_batches = int((batch > 1).sum())
    late_bars = int(batch[batch > 1].sum()) if len(batch) else 0
    st = {}
    try:
        st = json.load(open(d / "status.json"))
    except Exception:
        pass
    coverage = 100 * len(cyc) / BARS_PER_SESSION
    old_version = not (d / "status.json").exists()
    ok = coverage >= 90 and late_bars <= 3 and not old_version
    rows.append({"session": d.name, "bars": len(cyc), "coverage_%": round(coverage, 1),
                 "first_bar": str(ts.min())[11:16], "last_bar": str(ts.max())[11:16],
                 "missing_bars_inside": missing, "late_batches": late_batches, "late_bars": late_bars,
                 "fetch_ms_median": round(cyc["fetch_ms"].median(), 0) if "fetch_ms" in cyc else np.nan,
                 "bar_delay_s_median": round(cyc["bar_delay_s"].median(), 1) if "bar_delay_s" in cyc else np.nan,
                 "monitor": "background" if not old_version else "old in-browser",
                 "state": st.get("state", "-"), "verdict": "INCLUDE" if ok else "check/exclude"})
A = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(A.to_string(index=False))
A.to_csv(LIVE / "audit.csv", index=False)
print("\nSaved", LIVE / "audit.csv")