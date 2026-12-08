#!/usr/bin/env python3
"""
Real-time decision-support screening system + experiment harness
================================================================
Implements the system described in the manuscript:
  * incremental (O(1) per bar) EMA trend, MACD momentum, RSI strength
  * discrete indicator states (+1 / 0 / -1) and a deterministic gating rule
  * temporal confirmation (condition must hold for K consecutive bars)
  * structured alerts with prioritisation score
  * evaluation metrics: alert latency, throughput, signal frequency,
    signal persistence ratio, directional alignment rate
  * single-indicator baselines (ema / macd / rsi) on identical data
  * universe-size scaling benchmark
  * a live (market-hours) mode that logs the same metrics

Requirements: python>=3.9, numpy, pandas; yfinance only for real data.
    pip install numpy pandas yfinance

Examples
--------
  # 1) sanity check of the code on synthetic data (NOT for the paper)
  python nse_screening_experiment.py replay --synthetic --out results_synth

  # 2) historical intraday replay on real NSE data (5-minute bars)
  python nse_screening_experiment.py replay --interval 5m --period 30d \
         --symbols RELIANCE,TCS,INFY,HDFCBANK,ICICIBANK --out results_hist

  # 3) replay from your own CSV files: <dir>/<SYMBOL>.csv with columns
  #    datetime,close,volume
  python nse_screening_experiment.py replay --csv-dir my_data --out results_csv

  # 4) universe-size scaling benchmark (adds scaling.csv)
  python nse_screening_experiment.py replay --synthetic --scaling 10,25,50,100,200

  # 5) live monitoring during NSE hours (09:15-15:30 IST); one folder per day
  python nse_screening_experiment.py live --interval 5m --out live_day01 ...
  # 6) pool the live days, and build paper tables/figures from a replay run
  python nse_screening_experiment.py aggregate --dirs live_day01,live_day02 --out live_pooled
  python nse_screening_experiment.py report --dir results_hist
  # (live example)
  python nse_screening_experiment.py live --interval 5m --symbols RELIANCE,TCS,INFY

Every parameter below is a DEFAULT CHOSEN BY THIS SCRIPT. Report the values you
actually use in Table 1 of the paper, and fix them before you look at results.
"""
import argparse
import json
import math
import os
import platform
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

INTERVAL_SEC = {"1m": 60, "2m": 120, "5m": 300, "15m": 900, "30m": 1800}
DEFAULT_SYMBOLS = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN", "ITC",
                   "LT", "AXISBANK", "KOTAKBANK", "BHARTIARTL", "HINDUNILVR", "MARUTI",
                   "SUNPHARMA", "TATASTEEL", "WIPRO", "ONGC", "NTPC", "POWERGRID", "COALINDIA"]


# ----------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------
@dataclass
class Config:
    ema_short: int = 20
    ema_long: int = 50
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    rsi_period: int = 14
    rsi_lo: float = 30.0        # bearish strength band: rsi_lo <= RSI < 50
    rsi_hi: float = 70.0        # bullish strength band: 50 < RSI <= rsi_hi
    confirm_bars: int = 2       # consecutive bars the gated state must hold
    warmup_bars: int = 100      # bars per symbol before signals are allowed
    min_price: float = 10.0     # universe filter
    min_avg_volume: float = 0.0
    max_missing_frac: float = 0.2
    forward_windows: tuple = (3, 6, 12)   # bars; 6 x 5min = 30 min


# ----------------------------------------------------------------------------
# incremental indicators
# ----------------------------------------------------------------------------
class EMA:
    __slots__ = ("a", "v")

    def __init__(self, n):
        self.a = 2.0 / (n + 1.0)
        self.v = None

    def update(self, x):
        self.v = x if self.v is None else self.v + self.a * (x - self.v)
        return self.v


class RSI:
    """Wilder's RSI, updated incrementally."""
    __slots__ = ("n", "prev", "ag", "al", "cnt", "sg", "sl")

    def __init__(self, n):
        self.n = n
        self.prev = None
        self.ag = self.al = self.sg = self.sl = 0.0
        self.cnt = 0

    def update(self, x):
        if self.prev is None:
            self.prev = x
            return None
        d = x - self.prev
        self.prev = x
        g = d if d > 0 else 0.0
        l = -d if d < 0 else 0.0
        self.cnt += 1
        if self.cnt <= self.n:
            self.sg += g
            self.sl += l
            if self.cnt < self.n:
                return None
            self.ag, self.al = self.sg / self.n, self.sl / self.n
        else:
            self.ag = (self.ag * (self.n - 1) + g) / self.n
            self.al = (self.al * (self.n - 1) + l) / self.n
        if self.al == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + self.ag / self.al)


class SymbolState:
    def __init__(self, cfg):
        self.es, self.el = EMA(cfg.ema_short), EMA(cfg.ema_long)
        self.mf, self.ms, self.sg = EMA(cfg.macd_fast), EMA(cfg.macd_slow), EMA(cfg.macd_signal)
        self.rsi = RSI(cfg.rsi_period)
        self.n = 0
        self.run_dir = 0
        self.run_len = 0
        self.pending = None

    def update(self, x):
        self.n += 1
        es, el = self.es.update(x), self.el.update(x)
        macd = self.mf.update(x) - self.ms.update(x)
        sig = self.sg.update(macd)
        return es, el, macd, sig, macd - sig, self.rsi.update(x)


def indicator_states(es, el, hist, r, cfg):
    t = 1 if es > el else (-1 if es < el else 0)
    m = 1 if hist > 0 else (-1 if hist < 0 else 0)
    if r is None:
        s = 0
    elif 50 < r <= cfg.rsi_hi:
        s = 1
    elif cfg.rsi_lo <= r < 50:
        s = -1
    else:
        s = 0
    return t, m, s


def composite(mode, t, m, s):
    if mode == "gated":
        return t if (t != 0 and t == m == s) else 0
    return {"ema": t, "macd": m, "rsi": s}[mode]


# ----------------------------------------------------------------------------
# screening engine (same code path for replay and live)
# ----------------------------------------------------------------------------
class Engine:
    def __init__(self, names, mode, cfg, on_alert=None):
        self.names, self.mode, self.cfg = list(names), mode, cfg
        self.on_alert = on_alert                 # notification hook (console, messaging, dashboard ...)
        self.states = [SymbolState(cfg) for _ in self.names]
        self.t = 0
        self.alerts, self.cycles = [], []

    def process_cycle(self, prices, ts, record=True, extra=None):
        cfg, mode = self.cfg, self.mode
        t_ingest = time.perf_counter()          # data handed to the engine
        cyc, nproc = [], 0
        for si, x in enumerate(prices):
            if x != x:                           # NaN: no bar for this symbol
                continue
            nproc += 1
            st = self.states[si]
            es, el, macd, sig, hist, r = st.update(x)
            t, m, s = indicator_states(es, el, hist, r, cfg)
            comp = composite(mode, t, m, s) if st.n >= cfg.warmup_bars else 0
            if st.pending is not None:           # persistence of previous alert
                st.pending["persist_next"] = int(comp == st.pending["dir"])
                st.pending = None
            if comp != 0 and comp == st.run_dir:
                st.run_len += 1
            elif comp != 0:
                st.run_dir, st.run_len = comp, 1
            else:
                st.run_dir, st.run_len = 0, 0
            if st.run_len == cfg.confirm_bars:   # emit once per confirmed run
                score = (abs(es - el) / x * 1e4 + abs(hist) / x * 1e4
                         + (abs(r - 50.0) if r is not None else 0.0))
                a = {"ti": self.t, "si": si, "symbol": self.names[si], "ts": ts,
                     "dir": comp, "direction": "bullish" if comp > 0 else "bearish",
                     "price": x, "ema_s": es, "ema_l": el, "macd": macd,
                     "macd_signal": sig, "hist": hist, "rsi": r, "score": score,
                     "latency_ms": (time.perf_counter() - t_ingest) * 1000.0,
                     "rank": None, "persist_next": None}
                cyc.append(a)
                st.pending = a
                if record:
                    self.alerts.append(a)
        cyc.sort(key=lambda a: -a["score"])      # prioritisation within a cycle
        for k, a in enumerate(cyc, 1):
            a["rank"] = k
        if record and self.on_alert:
            for a in cyc:
                self.on_alert(a)
        if record:
            rec = {"t": self.t, "ts": ts, "n_symbols": nproc, "n_alerts": len(cyc),
                   "cycle_ms": (time.perf_counter() - t_ingest) * 1000.0}
            if extra:
                rec.update(extra)
            self.cycles.append(rec)
            self.t += 1
        return cyc


# ----------------------------------------------------------------------------
# data loading / preprocessing
# ----------------------------------------------------------------------------
def yf_wide(tickers, interval, period):
    import yfinance as yf
    raw = yf.download(tickers=tickers, interval=interval, period=period,
                      auto_adjust=False, progress=False, group_by="column", threads=True, timeout=30)
    close, vol = raw["Close"], raw["Volume"]
    if isinstance(close, pd.Series):
        close, vol = close.to_frame(tickers[0]), vol.to_frame(tickers[0])
    for d in (close, vol):
        d.columns = [str(c).replace(".NS", "") for c in d.columns]
        d.index = (d.index.tz_localize("UTC") if d.index.tz is None else d.index).tz_convert("Asia/Kolkata")
    return close, vol


LAST_ERROR = ""
LAST_FETCH_S = 0.0          # seconds spent inside data requests only (excludes deliberate pauses)


def check_connection(host="query2.finance.yahoo.com", timeout=6):
    """Is the Yahoo host reachable from this computer? Returns (ok, message)."""
    import socket
    try:
        socket.getaddrinfo(host, 443)
    except Exception as e:
        return False, ("DNS lookup failed for %s (%s). Your computer cannot resolve Yahoo's address: check Wi-Fi/"
                       "internet, turn off VPN/proxy, run 'ipconfig /flushdns', or set DNS to 8.8.8.8 / 1.1.1.1." % (host, e))
    try:
        socket.create_connection((host, 443), timeout=timeout).close()
    except Exception as e:
        return False, "Cannot connect to %s:443 (%s). A firewall/antivirus or the network may be blocking Python." % (host, e)
    return True, "Connection to Yahoo OK."


def _yf_error():
    try:
        import yfinance as yf
        errs = getattr(yf.shared, "_ERRORS", {}) or {}
        return str(next(iter(errs.values()))) if errs else ""
    except Exception:
        return ""


def download_wide(tickers, interval, period, chunk=40, retries=3, progress=None):
    """Chunked download that re-requests the symbols that are still missing (yfinance does not
    raise on network errors, it silently returns empty columns). Returns close, volume, failed."""
    global LAST_ERROR, LAST_FETCH_S
    LAST_ERROR = ""
    LAST_FETCH_S = 0.0
    closes, vols, failed = [], [], []
    chunks = [tickers[i:i + chunk] for i in range(0, len(tickers), chunk)]
    for ci, part in enumerate(chunks):
        pending = list(part)
        for attempt in range(retries + 1):
            try:
                _t0 = time.perf_counter()
                try:
                    c, v = yf_wide(pending, interval, period)
                finally:
                    LAST_FETCH_S += time.perf_counter() - _t0
                c = c.dropna(axis=1, how="all")
                v = v[c.columns]
                if c.shape[1]:
                    closes.append(c)
                    vols.append(v)
                have = set(c.columns)
                pending = [t for t in pending if t.replace(".NS", "") not in have]
                if pending:
                    LAST_ERROR = _yf_error() or "Yahoo returned no data for: %s ..." % ", ".join(pending[:3])
            except Exception as e:
                LAST_ERROR = "%s: %s" % (type(e).__name__, e)
            if not pending:
                break
            time.sleep(5 * (attempt + 1))        # back off, then ask again for the missing ones only
        failed += [t.replace(".NS", "") for t in pending]
        if progress:
            progress((ci + 1) / len(chunks))
        time.sleep(1.0)                          # be gentle with the data source (rate limits)
    if not closes:
        return pd.DataFrame(), pd.DataFrame(), failed
    close = pd.concat(closes, axis=1)
    vol = pd.concat(vols, axis=1)
    return close.sort_index(), vol.reindex(close.index), failed


def load_csv_dir(path):
    cl, vo = {}, {}
    for f in sorted(os.listdir(path)):
        if f.lower().endswith(".csv"):
            df = pd.read_csv(os.path.join(path, f))
            df.columns = [c.lower() for c in df.columns]
            idx = pd.to_datetime(df["datetime"])
            idx = idx.dt.tz_localize("Asia/Kolkata") if idx.dt.tz is None else idx.dt.tz_convert("Asia/Kolkata")
            sym = f[:-4].upper()
            cl[sym] = pd.Series(df["close"].values, index=idx)
            vo[sym] = pd.Series(df["volume"].values if "volume" in df else np.nan, index=idx)
    return pd.DataFrame(cl).sort_index(), pd.DataFrame(vo).sort_index()


def synthetic(n_symbols=20, n_days=20, bars=75, seed=7):
    """Regime-switching random walk, ONLY for testing that the code runs."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2025-01-06", periods=n_days)
    idx = pd.DatetimeIndex([d + pd.Timedelta(hours=9, minutes=15 + 5 * k)
                            for d in days for k in range(bars)]).tz_localize("Asia/Kolkata")
    T = len(idx)
    cl, vo = {}, {}
    for i in range(n_symbols):
        drift = np.zeros(T)
        for t in range(1, T):
            drift[t] = 0.98 * drift[t - 1] + rng.normal(0, 0.00006)
        ret = drift + rng.normal(0, 0.0008, T)
        cl["SYN%03d" % i] = pd.Series(100 * (1 + i % 7) * np.exp(np.cumsum(ret)), index=idx)
        vo[("SYN%03d" % i)] = pd.Series(rng.integers(1e4, 1e6, T).astype(float), index=idx)
    return pd.DataFrame(cl), pd.DataFrame(vo)


def preprocess(close, vol, cfg):
    log = {"symbols_in": int(close.shape[1])}
    close = close[~close.index.duplicated(keep="first")].sort_index().dropna(how="all")
    vol = vol.reindex(close.index)
    keep, dropped = [], {}
    for c in close.columns:
        miss = close[c].isna().mean()
        if miss > cfg.max_missing_frac:
            dropped[c] = "missing %.0f%%" % (100 * miss)
        elif close[c].median() < cfg.min_price:
            dropped[c] = "median price below min_price"
        elif cfg.min_avg_volume and vol[c].mean() < cfg.min_avg_volume:
            dropped[c] = "avg volume below min_avg_volume"
        else:
            keep.append(c)
    close = close[keep].where(close[keep] > 0)       # non-positive prices -> missing
    log.update(symbols_kept=len(keep), dropped=dropped, bars=int(len(close)),
               first_bar=str(close.index[0]), last_bar=str(close.index[-1]))
    return close, vol[keep], log


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def alerts_with_forward(engine, closes, ts_index, F):
    """One row per alert that has a valid forward price F bars later in the same session."""
    day = ts_index.normalize().asi8
    rows = []
    for a in engine.alerts:
        tj = a["ti"] + F
        if tj >= len(ts_index) or day[tj] != day[a["ti"]]:
            continue
        p1 = closes[tj, a["si"]]
        if p1 != p1:
            continue
        ret = p1 / a["price"] - 1.0
        rows.append({"symbol": a["symbol"], "ts": a["ts"], "day": int(day[a["ti"]]), "dir": a["dir"],
                     "ret": ret, "signed_bps": a["dir"] * ret * 1e4, "aligned": int(a["dir"] * ret > 0),
                     "latency_ms": a["latency_ms"]})
    return pd.DataFrame(rows, columns=["symbol", "ts", "day", "dir", "ret", "signed_bps", "aligned", "latency_ms"])


def day_bootstrap_ci(df, n_boot=2000, seed=0):
    """95% CI of the alignment rate, resampling trading days (alerts on one day are correlated)."""
    if df.empty:
        return (float("nan"), float("nan"))
    g = df.groupby("day")["aligned"].agg(["sum", "size"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    pct = g["sum"].values[idx].sum(1) / g["size"].values[idx].sum(1)
    return (float(np.percentile(pct, 2.5)), float(np.percentile(pct, 97.5)))


def summarize(mode, engine, closes, ts_index, cfg):
    A, C = engine.alerts, pd.DataFrame(engine.cycles)
    rows = []

    def add(metric, value):
        rows.append({"mode": mode, "metric": metric, "value": value})

    day = ts_index.normalize().asi8
    n_sess = len(np.unique(day))
    add("symbols", closes.shape[1])
    add("sessions", n_sess)
    add("cycles", len(C))
    add("alerts_total", len(A))
    add("alerts_per_session", len(A) / n_sess if n_sess else float("nan"))
    add("alerts_per_symbol_per_session", len(A) / n_sess / closes.shape[1] if n_sess else float("nan"))
    if A:
        lat = np.array([a["latency_ms"] for a in A])
        add("alert_latency_ms_median", float(np.median(lat)))
        add("alert_latency_ms_p95", float(np.percentile(lat, 95)))
        add("bullish_share", float(np.mean([a["dir"] > 0 for a in A])))
        pn = [a["persist_next"] for a in A if a["persist_next"] is not None]
        add("persistence_ratio_next_bar", float(np.mean(pn)) if pn else float("nan"))
        add("persistence_n", len(pn))
    if len(C):
        add("cycle_ms_median", float(C["cycle_ms"].median()))
        add("cycle_ms_p95", float(C["cycle_ms"].quantile(0.95)))
        add("symbols_per_cycle_mean", float(C["n_symbols"].mean()))
        add("throughput_symbols_per_s", float(C["n_symbols"].sum() / (C["cycle_ms"].sum() / 1000.0)))
    for F in cfg.forward_windows:
        if len(closes) <= F:
            continue
        same = day[F:] == day[:-F]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = closes[F:] / closes[:-F] - 1.0
        mask = same[:, None] & np.isfinite(r)
        p_up, p_dn = float((r[mask] > 0).mean()), float((r[mask] < 0).mean())
        df = alerts_with_forward(engine, closes, ts_index, F)
        n = len(df)
        add("align_F%d_n" % F, n)
        if n:
            k, nb = int(df["aligned"].sum()), int((df["dir"] > 0).sum())
            lo, hi = wilson(k, n)
            add("align_F%d_pct" % F, 100 * k / n)
            add("align_F%d_ci95_lo" % F, 100 * lo)
            add("align_F%d_ci95_hi" % F, 100 * hi)
            add("align_F%d_baserate_pct" % F, 100 * (nb * p_up + (n - nb) * p_dn) / n)
            add("align_F%d_mean_signed_ret_bps" % F, float(df["signed_bps"].mean()))
            blo, bhi = day_bootstrap_ci(df)
            add("align_F%d_dayboot_ci95_lo" % F, 100 * blo)
            add("align_F%d_dayboot_ci95_hi" % F, 100 * bhi)
            add("align_F%d_days_with_alerts" % F, int(df["day"].nunique()))
    return rows


def run_replay_mode(mode, close_df, cfg):
    closes = close_df.values.astype(float)
    eng = Engine(list(close_df.columns), mode, cfg)
    for ti in range(len(close_df)):
        eng.process_cycle(closes[ti], close_df.index[ti])
    return eng, closes


def scaling_benchmark(close_df, cfg, sizes, repeats=3):
    base = close_df.values.astype(float)
    out = []
    for n in sizes:
        big = np.tile(base, (1, int(math.ceil(n / base.shape[1]))))[:, :n]
        names = ["S%d" % i for i in range(n)]
        for rep in range(repeats):
            eng = Engine(names, "gated", cfg)
            for ti in range(len(big)):
                eng.process_cycle(big[ti], close_df.index[ti])
            C = pd.DataFrame(eng.cycles)
            out.append({"universe_size": n, "repeat": rep, "cycle_ms_median": C["cycle_ms"].median(),
                        "cycle_ms_p95": C["cycle_ms"].quantile(0.95),
                        "us_per_symbol_median": 1000 * (C["cycle_ms"] / C["n_symbols"]).median()})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------
# output helpers
# ----------------------------------------------------------------------------
def run_info():
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "processor": platform.processor(), "cpu_count": os.cpu_count(),
            "numpy": np.__version__, "pandas": pd.__version__,
            "timer_resolution_s": time.get_clock_info("perf_counter").resolution,
            "run_started": datetime.now().isoformat(timespec="seconds")}
    try:
        import yfinance
        info["yfinance"] = yfinance.__version__
    except Exception:
        pass
    return info


def save_results(out, engines, closes_by_mode, ts_index, cfg, pre_log):
    os.makedirs(out, exist_ok=True)
    summ, alerts, cycles = [], [], []
    for mode, eng in engines.items():
        summ += summarize(mode, eng, closes_by_mode[mode], ts_index, cfg)
        alerts += [{**{k: v for k, v in a.items() if k not in ("ti", "si")}, "mode": mode} for a in eng.alerts]
        cycles += [{**c, "mode": mode} for c in eng.cycles]
    pd.DataFrame(alerts).to_csv(os.path.join(out, "alerts.csv"), index=False)
    pd.DataFrame(cycles).to_csv(os.path.join(out, "cycles.csv"), index=False)
    S = pd.DataFrame(summ)
    S.to_csv(os.path.join(out, "summary.csv"), index=False)
    json.dump(asdict(cfg), open(os.path.join(out, "config.json"), "w"), indent=2)
    json.dump(run_info(), open(os.path.join(out, "run_info.json"), "w"), indent=2)
    json.dump(pre_log, open(os.path.join(out, "preprocessing.json"), "w"), indent=2)
    wide = S.pivot_table(index="metric", columns="mode", values="value", aggfunc="first")
    print("\n=== summary (one column per screening mode) ===")
    print(wide.to_string(float_format=lambda v: "%.3f" % v))
    print("\nFiles written to:", os.path.abspath(out))


# ----------------------------------------------------------------------------
# commands
# ----------------------------------------------------------------------------
def pick_symbols(args):
    if getattr(args, "symbols_file", None):      # one symbol per line (e.g. the NIFTY 50 list from nseindia.com)
        with open(args.symbols_file) as fh:
            return [ln.strip().upper().replace(".NS", "") for ln in fh if ln.strip() and not ln.startswith("#")]
    if args.symbols:
        return [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    try:                                         # optional: reuse your universe.py
        sys.path.insert(0, os.getcwd())
        from universe import NSE500
        syms = [str(s).replace(".NS", "") for s in NSE500]
        return syms[: args.max_symbols] if args.max_symbols else syms
    except Exception:
        return DEFAULT_SYMBOLS


def cmd_replay(args, cfg):
    if args.synthetic:
        close, vol = synthetic()
        print("USING SYNTHETIC DATA - results are for code testing only.")
    elif args.csv_dir:
        close, vol = load_csv_dir(args.csv_dir)
    else:
        syms = pick_symbols(args)
        print("Downloading %d symbols, %s bars, period %s ..." % (len(syms), args.interval, args.period))
        close, vol = yf_wide([s + ".NS" for s in syms], args.interval, args.period)
    close, vol, pre = preprocess(close, vol, cfg)
    os.makedirs(args.out, exist_ok=True)
    close.to_csv(os.path.join(args.out, "data_snapshot_close.csv"))    # for the data-availability statement
    print("Universe: %d symbols, %d bars (%s -> %s)" % (close.shape[1], len(close),
                                                         pre["first_bar"], pre["last_bar"]))
    engines, closes_by_mode = {}, {}
    for mode in args.modes.split(","):
        engines[mode], closes_by_mode[mode] = run_replay_mode(mode, close, cfg)
    save_results(args.out, engines, closes_by_mode, close.index, cfg, pre)
    if args.scaling:
        sizes = [int(x) for x in args.scaling.split(",")]
        sc = scaling_benchmark(close, cfg, sizes)
        sc.to_csv(os.path.join(args.out, "scaling.csv"), index=False)
        print("\n=== scaling (median over repeats) ===")
        print(sc.groupby("universe_size")[["cycle_ms_median", "cycle_ms_p95", "us_per_symbol_median"]]
              .median().to_string(float_format=lambda v: "%.3f" % v))


def _retry_write(path, writer, retries=10):
    """Write to a temp file and rename it; retry when Windows/OneDrive/another program has the file locked.
    Never raises: the monitor must not die because a status or log file was busy for a moment."""
    tmp = path + ".tmp"
    for i in range(retries):
        try:
            writer(tmp)
            os.replace(tmp, path)
            return True
        except OSError:
            time.sleep(0.2 * (i + 1))
    try:                                         # last resort: write in place
        writer(path)
        return True
    except OSError:
        return False


def _json_writer(obj):
    def w(path):
        with open(path, "w") as f:
            json.dump(obj, f)
    return w


def _csv_writer(df, index=True):
    return lambda path: df.to_csv(path, index=index)


def keep_awake(on=True):
    """Windows: stop the computer from going to sleep while the monitor runs."""
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)
        except Exception:
            pass


def autosave_live(out, eng, rows, tss, cfg):
    os.makedirs(out, exist_ok=True)
    ok = True
    if rows:
        ok &= _retry_write(os.path.join(out, "live_close.csv"),
                           _csv_writer(pd.DataFrame(np.vstack(rows), index=pd.DatetimeIndex(tss), columns=eng.names)))
    A = pd.DataFrame([{k: v for k, v in a.items() if k not in ("ti", "si")} for a in eng.alerts])
    ok &= _retry_write(os.path.join(out, "alerts.csv"), _csv_writer(A, index=False))
    ok &= _retry_write(os.path.join(out, "cycles.csv"), _csv_writer(pd.DataFrame(eng.cycles), index=False))
    ok &= _retry_write(os.path.join(out, "config.json"), _json_writer(asdict(cfg)))
    return ok


def cmd_live(args, cfg):
    """Live monitor. Runs as an independent process (it does not need a browser), writes status.json as a
    heartbeat, autosaves after every bar, and stops at market close or when a file named STOP appears."""
    from zoneinfo import ZoneInfo
    IST = ZoneInfo("Asia/Kolkata")
    sec = INTERVAL_SEC[args.interval]
    out = args.out
    os.makedirs(out, exist_ok=True)
    stop_flag = os.path.join(out, "STOP")
    if os.path.exists(stop_flag):
        os.remove(stop_flag)
    state = {"pid": os.getpid(), "started": datetime.now().isoformat(timespec="seconds"), "bars": 0, "alerts": 0}

    def status(**kw):
        state.update(kw)
        state["updated"] = datetime.now().isoformat(timespec="seconds")
        _retry_write(os.path.join(out, "status.json"), _json_writer(state))

    def log(msg):
        print(datetime.now().strftime("%H:%M:%S"), msg, flush=True)

    def notify(a):
        log("ALERT %-12s %-8s rank=%d price=%.2f rsi=%.1f latency=%.3fms" % (
            a["symbol"], a["direction"], a["rank"], a["price"], a["rsi"], a["latency_ms"]))

    now = datetime.now(IST)
    if not getattr(args, "ignore_market_hours", False):
        if now.weekday() >= 5 or now > now.replace(hour=15, minute=30, second=0, microsecond=0):
            status(state="closed", message="Market is closed now (weekend or after 15:30 IST).")
            log("Market closed; nothing to do.")
            return
    ok, msg = check_connection()
    if not ok:
        status(state="error", message=msg)
        log(msg)
        return
    keep_awake(True)
    try:
        syms = pick_symbols(args)
        tickers = [s + ".NS" for s in syms]
        status(state="warming_up", universe_requested=len(syms))
        close, _, failed = download_wide(tickers, args.interval, "5d", chunk=40)
        if close.empty or len(failed) > 0.05 * len(syms):
            m = "History incomplete: %d of %d symbols failed (%s)." % (len(failed), len(syms), LAST_ERROR or "network problem")
            status(state="error", message=m)
            log(m)
            return
        names = list(close.columns)
        eng = Engine(names, "gated", cfg, on_alert=notify)
        close = close[close.index + pd.Timedelta(seconds=sec) <= pd.Timestamp.now(tz=IST)]
        for ts, row in close.iterrows():
            eng.process_cycle(row.values.astype(float), ts, record=False)
        last_ts = close.index[-1]
        rows, tss = [], []
        status(state="waiting", universe=len(names), failed=failed, message="Warm-up done (%d bars)." % len(close))
        log("Warm-up done (%d symbols, %d bars). Monitoring ..." % (len(names), len(close)))
        stopped = False
        while not stopped:
            now = datetime.now(IST)
            if not getattr(args, "ignore_market_hours", False) and \
                    now > now.replace(hour=15, minute=30, second=0, microsecond=0) + timedelta(seconds=sec):
                break
            nxt = math.ceil(time.time() / sec) * sec + args.poll_delay
            while time.time() < nxt:
                if os.path.exists(stop_flag):
                    stopped = True
                    break
                status(state="waiting", next_poll_s=int(max(0, nxt - time.time())))
                time.sleep(min(5.0, max(0.05, nxt - time.time())))
            if stopped:
                break
            for attempt in range(4):                     # data can lag a little behind the bar close
                t0 = time.perf_counter()
                try:
                    c, _, _ = download_wide(tickers, args.interval, "1d", chunk=100, retries=0)
                except Exception as e:
                    log("fetch failed: %s" % e)
                    c = pd.DataFrame()
                fetch_ms = LAST_FETCH_S * 1000.0            # request time only (no deliberate pauses)
                if len(c):
                    c = c.reindex(columns=names)
                    c = c[c.index + pd.Timedelta(seconds=sec) <= pd.Timestamp.now(tz=IST)]
                    new = c[c.index > last_ts]
                    if len(new):
                        for ts, row in new.iterrows():
                            vals = row.values.astype(float)
                            delay = (pd.Timestamp.now(tz=IST) - (ts + pd.Timedelta(seconds=sec))).total_seconds()
                            eng.process_cycle(vals, ts, record=True, extra={"fetch_ms": fetch_ms, "bar_delay_s": delay})
                            rows.append(vals)
                            tss.append(ts)
                            last_ts = ts
                        if not autosave_live(out, eng, rows, tss, cfg):
                            log("warning: could not save some files (busy); will retry on the next bar")
                        status(state="monitoring", bars=len(rows), alerts=len(eng.alerts), last_bar=str(last_ts))
                        log("bar %s processed (%d bars, %d alerts)" % (last_ts.strftime("%H:%M"), len(rows), len(eng.alerts)))
                        break
                else:
                    log("no data returned (network problem?) - will retry")
                if os.path.exists(stop_flag):
                    stopped = True
                    break
                time.sleep(15)
        if rows:
            autosave_live(out, eng, rows, tss, cfg)
            save_results(out, {"gated": eng}, {"gated": np.vstack(rows)}, pd.DatetimeIndex(tss), cfg,
                         {"mode": "live", "symbols": names, "bars": len(tss)})
            status(state="finished", bars=len(rows), alerts=len(eng.alerts), message="Session finalized (summary.csv written).")
            log("Session finalized.")
        else:
            status(state="finished", message="No bars were processed.")
            log("No bars were processed.")
    except Exception as e:                               # never die silently
        status(state="error", message="%s: %s" % (type(e).__name__, e))
        log("ERROR %s: %s" % (type(e).__name__, e))
        raise
    finally:
        keep_awake(False)


def _read(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def cmd_aggregate(args, cfg):
    """Pool live-session folders. Several folders from the same date count as ONE trading day.
    Bars processed late (catch-up after a connection gap) are reported separately from on-time bars."""
    import re
    dirs = [d.strip() for d in args.dirs.split(",") if d.strip()]
    lat_all, lat_ok, cyc_all, persist = [], [], [], []
    per_day = {}
    pooled = {F: {"n": 0, "k": 0.0, "base": 0.0, "ret": 0.0} for F in cfg.forward_windows}
    for d in dirs:
        m = re.search(r"live_(\d{8})", os.path.basename(os.path.normpath(d)))
        day = m.group(1) if m else os.path.basename(d)
        A, C, S = _read(os.path.join(d, "alerts.csv")), _read(os.path.join(d, "cycles.csv")), _read(os.path.join(d, "summary.csv"))
        if "mode" in A:
            A = A[A["mode"] == "gated"]
        if "mode" in C:
            C = C[C["mode"] == "gated"]
        if "mode" in S:
            S = S[S["mode"] == "gated"]
        per_day[day] = per_day.get(day, 0) + len(A)
        if len(C) and "fetch_ms" in C:
            C = C.copy()
            C["late"] = C.groupby("fetch_ms")["fetch_ms"].transform("size") > 1
        elif len(C):
            C = C.copy()
            C["late"] = False
        if len(A):
            late_ts = set(C.loc[C["late"], "ts"]) if len(C) else set()
            A = A.copy()
            A["late"] = A["ts"].isin(late_ts)
            lat_all.append(A["latency_ms"])
            lat_ok.append(A.loc[~A["late"], "latency_ms"])
            persist.append(A["persist_next"].dropna())
        cyc_all.append(C)
        M = S.set_index("metric")["value"] if len(S) else pd.Series(dtype=float)
        for F in cfg.forward_windows:
            n = M.get("align_F%d_n" % F, 0)
            if n and n == n:
                pooled[F]["n"] += n
                pooled[F]["k"] += n * M["align_F%d_pct" % F] / 100.0
                pooled[F]["base"] += n * M["align_F%d_baserate_pct" % F] / 100.0
                pooled[F]["ret"] += n * M["align_F%d_mean_signed_ret_bps" % F]
    counts = list(per_day.values())
    rows = [{"metric": "folders_pooled", "value": len(dirs)},
            {"metric": "trading_days", "value": len(per_day)},
            {"metric": "alerts_total", "value": sum(counts)},
            {"metric": "alerts_per_day_mean", "value": float(np.mean(counts))},
            {"metric": "alerts_per_day_min", "value": min(counts)},
            {"metric": "alerts_per_day_max", "value": max(counts)}]
    if lat_all:
        L, Lo = pd.concat(lat_all), pd.concat(lat_ok)
        rows += [{"metric": "alert_latency_ms_median", "value": L.median()},
                 {"metric": "alert_latency_ms_p95", "value": L.quantile(0.95)}]
        if len(Lo):
            rows += [{"metric": "alert_latency_ms_median_ontime", "value": Lo.median()},
                     {"metric": "alert_latency_ms_p95_ontime", "value": Lo.quantile(0.95)}]
    if persist:
        rows.append({"metric": "persistence_ratio_next_bar", "value": pd.concat(persist).mean()})
    Call = pd.concat(cyc_all) if cyc_all else pd.DataFrame()
    if len(Call):
        ok = Call[~Call["late"]]
        rows += [{"metric": "bars_total", "value": len(Call)},
                 {"metric": "bars_late_catchup", "value": int(Call["late"].sum())},
                 {"metric": "late_bar_share_pct", "value": 100.0 * Call["late"].mean()},
                 {"metric": "cycle_ms_median", "value": Call["cycle_ms"].median()},
                 {"metric": "cycle_ms_p95", "value": Call["cycle_ms"].quantile(0.95)},
                 {"metric": "symbols_per_cycle_mean", "value": Call["n_symbols"].mean()}]
        for col in ("fetch_ms", "bar_delay_s"):
            if col in Call:
                rows += [{"metric": col + "_median_ontime", "value": ok[col].median()},
                         {"metric": col + "_p95_ontime", "value": ok[col].quantile(0.95)},
                         {"metric": col + "_median_all", "value": Call[col].median()}]
    for F, v in pooled.items():
        if v["n"]:
            lo, hi = wilson(v["k"], v["n"])
            rows += [{"metric": "align_F%d_n" % F, "value": v["n"]},
                     {"metric": "align_F%d_pct" % F, "value": 100 * v["k"] / v["n"]},
                     {"metric": "align_F%d_ci95_lo" % F, "value": 100 * lo},
                     {"metric": "align_F%d_ci95_hi" % F, "value": 100 * hi},
                     {"metric": "align_F%d_baserate_pct" % F, "value": 100 * v["base"] / v["n"]},
                     {"metric": "align_F%d_mean_signed_ret_bps" % F, "value": v["ret"] / v["n"]}]
    out = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    out.to_csv(os.path.join(args.out, "live_summary.csv"), index=False)
    print(out.to_string(index=False, float_format=lambda v: "%.3f" % v))
    print("\nWritten to", os.path.abspath(os.path.join(args.out, "live_summary.csv")))


def cmd_finalize(args, cfg):
    """Rebuild summary.csv for a live folder that was autosaved but never finalized (old in-browser monitor,
    crash, or Stop). Uses alerts.csv, cycles.csv and live_close.csv from that folder."""
    from types import SimpleNamespace
    d = args.dir
    cl = pd.read_csv(os.path.join(d, "live_close.csv"), index_col=0)
    cl.index = pd.to_datetime(cl.index, utc=True).tz_convert("Asia/Kolkata")
    A = _read(os.path.join(d, "alerts.csv"))
    C = _read(os.path.join(d, "cycles.csv"))
    pos = {t: i for i, t in enumerate(cl.index)}
    col = {c: i for i, c in enumerate(cl.columns)}
    alerts = []
    for r in A.to_dict("records"):
        t = pd.to_datetime(r["ts"], utc=True).tz_convert("Asia/Kolkata")
        if t in pos and r["symbol"] in col:
            pn = r.get("persist_next")
            alerts.append({"ti": pos[t], "si": col[r["symbol"]], "symbol": r["symbol"], "ts": t, "dir": int(r["dir"]),
                           "price": float(r["price"]), "latency_ms": float(r["latency_ms"]),
                           "persist_next": None if pn != pn else int(pn)})
    eng = SimpleNamespace(alerts=alerts, cycles=C.to_dict("records"))
    rows = summarize("gated", eng, cl.values.astype(float), cl.index, cfg)
    pd.DataFrame(rows).to_csv(os.path.join(d, "summary.csv"), index=False)
    print("summary.csv written for", d, "(%d bars, %d alerts)" % (len(cl), len(alerts)))


def cmd_report(args, cfg):
    """Turn a replay results folder into the paper's tables and figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = args.dir
    S = pd.read_csv(os.path.join(d, "summary.csv"))
    W = S.pivot_table(index="metric", columns="mode", values="value", aggfunc="first")
    F = cfg.forward_windows[1]
    t2 = ["symbols", "sessions", "cycles", "alerts_total", "alerts_per_session", "alert_latency_ms_median",
          "alert_latency_ms_p95", "cycle_ms_median", "cycle_ms_p95", "throughput_symbols_per_s",
          "persistence_ratio_next_bar", "align_F%d_pct" % F, "align_F%d_ci95_lo" % F, "align_F%d_ci95_hi" % F,
          "align_F%d_dayboot_ci95_lo" % F, "align_F%d_dayboot_ci95_hi" % F, "align_F%d_baserate_pct" % F]
    W.loc[[m for m in t2 if m in W.index], ["gated"]].to_csv(os.path.join(d, "table2_system_metrics.csv"))
    t3 = ["alerts_per_session", "persistence_ratio_next_bar", "align_F%d_pct" % F, "align_F%d_ci95_lo" % F,
          "align_F%d_ci95_hi" % F, "align_F%d_baserate_pct" % F, "align_F%d_mean_signed_ret_bps" % F]
    cols = [c for c in ["gated", "ema", "macd", "rsi"] if c in W.columns]
    W.loc[[m for m in t3 if m in W.index], cols].T.to_csv(os.path.join(d, "table3_baselines.csv"))
    W.to_csv(os.path.join(d, "table_all_metrics.csv"))
    print("Table 2 (gated):\n", W.loc[[m for m in t2 if m in W.index], ["gated"]].to_string(float_format=lambda v: "%.3f" % v))
    print("\nTable 3 (modes, F=%d bars):\n" % F, W.loc[[m for m in t3 if m in W.index], cols].T.to_string(float_format=lambda v: "%.3f" % v))
    sc_path = os.path.join(d, "scaling.csv")
    if os.path.exists(sc_path):
        sc = pd.read_csv(sc_path).groupby("universe_size")[["cycle_ms_median", "cycle_ms_p95", "us_per_symbol_median"]].median()
        sc.to_csv(os.path.join(d, "table4_scaling.csv"))
        fig, ax = plt.subplots(figsize=(5, 3.4), dpi=200)
        ax.plot(sc.index, sc["cycle_ms_median"], "o-", color="black", label="median")
        ax.plot(sc.index, sc["cycle_ms_p95"], "s--", color="gray", label="95th percentile")
        ax.set_xlabel("Universe size (securities)")
        ax.set_ylabel("Cycle processing time (ms)")
        ax.legend(frameon=False)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(d, "fig2_scaling.png"))
        print("\nTable 4 (scaling):\n", sc.to_string(float_format=lambda v: "%.3f" % v))
    A = _read(os.path.join(d, "alerts.csv"))
    if len(A) and "mode" in A:
        A = A[A["mode"] == "gated"]
    if len(A):
        fig, ax = plt.subplots(figsize=(5, 3.4), dpi=200)
        ax.hist(A["latency_ms"], bins=40, color="gray", edgecolor="black")
        ax.set_xlabel("Alert latency (ms)")
        ax.set_ylabel("Number of alerts")
        fig.tight_layout()
        fig.savefig(os.path.join(d, "fig3_latency_hist.png"))
    print("\nTables and figures written to", os.path.abspath(d))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("replay", "live"):
        p = sub.add_parser(name)
        p.add_argument("--symbols", help="comma list, e.g. RELIANCE,TCS (default: universe.py or built-in list)")
        p.add_argument("--symbols-file", help="text file, one NSE symbol per line (overrides --symbols)")
        p.add_argument("--max-symbols", type=int)
        p.add_argument("--interval", default="5m", choices=list(INTERVAL_SEC))
        p.add_argument("--out", default="results_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
        for f in ("ema_short", "ema_long", "macd_fast", "macd_slow", "macd_signal", "rsi_period",
                  "confirm_bars", "warmup_bars"):
            p.add_argument("--" + f.replace("_", "-"), type=int, default=getattr(Config, f))
        p.add_argument("--rsi-lo", type=float, default=Config.rsi_lo)
        p.add_argument("--rsi-hi", type=float, default=Config.rsi_hi)
        p.add_argument("--min-price", type=float, default=Config.min_price)
        p.add_argument("--min-avg-volume", type=float, default=Config.min_avg_volume)
        p.add_argument("--forward-windows", default="3,6,12", help="comma list of bars")
        if name == "replay":
            p.add_argument("--period", default="30d", help="yfinance period; 5m bars are limited to ~60d")
            p.add_argument("--csv-dir")
            p.add_argument("--synthetic", action="store_true")
            p.add_argument("--modes", default="gated,ema,macd,rsi")
            p.add_argument("--scaling", help="comma list of universe sizes, e.g. 10,25,50,100,200")
        else:
            p.add_argument("--poll-delay", type=float, default=5.0, help="seconds after bar close before polling")
            p.add_argument("--ignore-market-hours", action="store_true", help="testing only")
    pa = sub.add_parser("aggregate", help="pool several live-session folders")
    pa.add_argument("--dirs", required=True, help="comma list of live result folders")
    pa.add_argument("--out", default="results_live_pooled")
    pf = sub.add_parser("finalize", help="rebuild summary.csv for a live folder that was not finalized")
    pf.add_argument("--dir", required=True)
    pr = sub.add_parser("report", help="make paper tables/figures from a replay folder")
    pr.add_argument("--dir", required=True)
    args = ap.parse_args()
    if args.cmd in ("aggregate", "report", "finalize"):
        {"aggregate": cmd_aggregate, "report": cmd_report, "finalize": cmd_finalize}[args.cmd](args, Config())
        return
    cfg = Config(ema_short=args.ema_short, ema_long=args.ema_long, macd_fast=args.macd_fast,
                 macd_slow=args.macd_slow, macd_signal=args.macd_signal, rsi_period=args.rsi_period,
                 rsi_lo=args.rsi_lo, rsi_hi=args.rsi_hi, confirm_bars=args.confirm_bars,
                 warmup_bars=args.warmup_bars, min_price=args.min_price, min_avg_volume=args.min_avg_volume,
                 forward_windows=tuple(int(x) for x in args.forward_windows.split(",") if x.strip()))
    os.makedirs(args.out, exist_ok=True)
    (cmd_replay if args.cmd == "replay" else cmd_live)(args, cfg)


if __name__ == "__main__":
    main()