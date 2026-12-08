"""
Streamlit application for the real-time screening experiment (NIFTY 200)
========================================================================
Put these three files in ONE folder:
    streamlit_experiment_app.py      (this file)
    nse_screening_experiment.py      (the screening engine)
    ind_nifty200list.csv             (your NIFTY 200 list from NSE)

Install and run:
    pip install streamlit numpy pandas yfinance matplotlib
    streamlit run streamlit_experiment_app.py

Workflow (tabs):  1 Data  ->  2 Replay experiment  ->  3 Results & robustness
                  4 Live monitoring (market hours)  ->  5 Pool live days  ->  6 Export
Everything is saved on disk (folders data/, runs/, live_runs/), so you can close the app
and come back later.
"""
import contextlib
import io
import itertools
import json
import math
import os
import subprocess
import sys
import time
import zipfile
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import nse_screening_experiment as ex

BASE = Path(__file__).resolve().parent
DATA_DIR, RUNS_DIR, LIVE_DIR = BASE / "data", BASE / "runs", BASE / "live_runs"
for d in (DATA_DIR, RUNS_DIR, LIVE_DIR):
    d.mkdir(exist_ok=True)
DEFAULT_CSV = BASE / "ind_nifty200list.csv"
IST = "Asia/Kolkata"
MAX_PERIOD = {"1m": "7d", "5m": "59d", "15m": "59d", "30m": "59d"}


# ----------------------------------------------------------------------------
# helpers (no Streamlit calls: easy to test)
# ----------------------------------------------------------------------------
def silent(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        return fn(*a, **k)


def load_universe(file_or_path):
    df = pd.read_csv(file_or_path)
    df.columns = [c.strip() for c in df.columns]
    need = {"Symbol", "Industry"}
    if not need.issubset(df.columns):
        raise ValueError("CSV needs the columns: Symbol, Industry (NSE index list format).")
    if "Series" in df.columns:
        df = df[df["Series"].astype(str).str.upper() == "EQ"]
    df["Symbol"] = df["Symbol"].astype(str).str.strip().str.upper()
    return df.drop_duplicates("Symbol").reset_index(drop=True)


def choose_symbols(uni, industries, n, mode, seed):
    u = uni[uni["Industry"].isin(industries)] if industries else uni
    syms = list(u["Symbol"])
    if n < len(syms):
        if mode == "Random sample (seeded)":
            syms = [str(x) for x in np.random.default_rng(seed).choice(syms, size=n, replace=False)]
        else:
            syms = syms[:n]
    return syms


def read_snapshot(close_path):
    close_path = Path(close_path)
    close = pd.read_csv(close_path, index_col=0)
    vol = pd.read_csv(str(close_path).replace("_close.csv", "_volume.csv"), index_col=0)
    for d in (close, vol):
        d.index = pd.to_datetime(d.index, utc=True).tz_convert(IST)
    meta = json.load(open(str(close_path).replace("_close.csv", "_meta.json")))
    return close, vol, meta


def save_snapshot(close, vol, meta, tag):
    stem = DATA_DIR / tag
    close.to_csv(str(stem) + "_close.csv")
    vol.to_csv(str(stem) + "_volume.csv")
    json.dump(meta, open(str(stem) + "_meta.json", "w"), indent=2)


def list_snapshots():
    return sorted(DATA_DIR.glob("*_close.csv"), reverse=True)


def cfg_from_sidebar(p):
    return ex.Config(ema_short=p["ema_short"], ema_long=p["ema_long"], macd_fast=p["macd_fast"],
                     macd_slow=p["macd_slow"], macd_signal=p["macd_signal"], rsi_period=p["rsi_period"],
                     rsi_lo=p["rsi_lo"], rsi_hi=p["rsi_hi"], confirm_bars=p["confirm_bars"],
                     warmup_bars=p["warmup_bars"], min_price=p["min_price"],
                     min_avg_volume=p["min_avg_volume"], forward_windows=tuple(p["forward_windows"]))


def wilson_df(k, n):
    lo, hi = ex.wilson(k, n)
    return 100 * lo, 100 * hi


def group_alignment(df, key, min_n=30):
    rows = []
    for g, d in df.groupby(key):
        n, k = len(d), int(d["aligned"].sum())
        lo, hi = wilson_df(k, n) if n else (np.nan, np.nan)
        rows.append({key: g, "alerts": n, "alignment_%": 100 * k / n, "ci95_lo": lo, "ci95_hi": hi,
                     "mean_signed_bps": d["signed_bps"].mean(), "note": "" if n >= min_n else "n < %d" % min_n})
    return pd.DataFrame(rows).sort_values("alerts", ascending=False) if rows else pd.DataFrame()


def zip_folder(folder):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in Path(folder).rglob("*"):
            if f.is_file():
                z.write(f, f.relative_to(Path(folder).parent))
    return buf.getvalue()


def market_state():
    now = pd.Timestamp.now(tz=IST)
    if now.weekday() >= 5:
        return "closed", "It is a weekend: the market is closed."
    o, c = now.replace(hour=9, minute=15, second=0, microsecond=0), now.replace(hour=15, minute=30, second=0, microsecond=0)
    if now < o:
        return "pre", "Market opens at 09:15 IST (%s now). You can prepare and start; it will wait." % now.strftime("%H:%M")
    if now > c:
        return "closed", "The market closed at 15:30 IST. Come back on the next trading day."
    return "open", "Market is open (%s IST)." % now.strftime("%H:%M")


# ----------------------------------------------------------------------------
# live monitoring runs as a separate background process (independent of the browser)
# ----------------------------------------------------------------------------
def start_worker(symbols, interval, cfg, delay):
    folder = LIVE_DIR / datetime.now().strftime("live_%Y%m%d_%H%M")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "universe.txt").write_text("\n".join(symbols))
    c = asdict(cfg)
    cmd = [sys.executable, str(BASE / "nse_screening_experiment.py"), "live",
           "--symbols-file", str(folder / "universe.txt"), "--interval", interval, "--out", str(folder),
           "--poll-delay", str(delay), "--forward-windows", ",".join(str(x) for x in c["forward_windows"])]
    for k in ("ema_short", "ema_long", "macd_fast", "macd_slow", "macd_signal", "rsi_period", "confirm_bars",
              "warmup_bars", "rsi_lo", "rsi_hi", "min_price", "min_avg_volume"):
        cmd += ["--" + k.replace("_", "-"), str(c[k])]
    log = open(folder / "monitor.log", "w")
    kw = {"creationflags": 0x00000008 | 0x00000200} if os.name == "nt" else {"start_new_session": True}
    subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(BASE), **kw)
    return folder


def read_status(folder):
    try:
        with open(Path(folder) / "status.json") as f:
            return json.load(f)
    except Exception:
        return {}


def worker_alive(stt):
    try:
        age = (datetime.now() - datetime.fromisoformat(stt["updated"])).total_seconds()
    except Exception:
        return False
    return age < 60 and stt.get("state") in ("starting", "warming_up", "waiting", "monitoring")


def live_panel(folder):
    folder = Path(folder)
    stt = read_status(folder)
    if not stt:
        st.info("Starting ... (the status file appears in a few seconds). Click Refresh.")
        return
    alive = worker_alive(stt)
    state = stt.get("state", "?")
    if state == "error":
        st.error(stt.get("message", "error"))
    elif state == "closed":
        st.warning(stt.get("message", "Market closed."))
    elif state == "finished":
        st.success(stt.get("message", "Finished."))
    elif alive:
        st.success("Running in the background (state: %s). You can minimize or close this browser; the monitor keeps "
                   "going as long as the computer is on and online." % state)
    else:
        st.error("The monitor stopped sending heartbeats (last update %s, state '%s'). If it was not stopped on "
                 "purpose, check monitor.log below, then start a new session." % (stt.get("updated"), state))
    C = _read_csv(folder / "cycles.csv")
    a, b, c, d = st.columns(4)
    a.metric("Bars processed", stt.get("bars", 0))
    b.metric("Alerts", stt.get("alerts", 0))
    c.metric("Last bar", str(stt.get("last_bar", "-"))[11:16])
    d.metric("Median fetch (ms) / bar delay (s)", "%.0f / %.0f" % (C["fetch_ms"].median(), C["bar_delay_s"].median())
             if len(C) and "bar_delay_s" in C else "-")
    A = _read_csv(folder / "alerts.csv")
    if len(A):
        A = A.iloc[::-1].head(100)
        st.dataframe(A[[c for c in ["ts", "symbol", "direction", "rank", "price", "rsi", "score", "latency_ms"] if c in A]],
                     hide_index=True)
    lg = folder / "monitor.log"
    if lg.exists():
        with st.expander("monitor.log (last 15 lines)"):
            st.code("\n".join(lg.read_text(errors="ignore").splitlines()[-15:]))
    if state == "finished" and (folder / "summary.csv").exists():
        st.dataframe(pd.read_csv(folder / "summary.csv"), hide_index=True)


def _read_csv(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


# ----------------------------------------------------------------------------
# user interface
# ----------------------------------------------------------------------------
def sidebar():
    sb = st.sidebar
    sb.header("Universe")
    up = sb.file_uploader("NIFTY 200 list (CSV)", type="csv")
    try:
        uni = load_universe(up if up else DEFAULT_CSV)
    except Exception as e:
        sb.error("Cannot read the universe file: %s" % e)
        st.stop()
    inds = sb.multiselect("Industries (empty = all)", sorted(uni["Industry"].unique()))
    pool = uni[uni["Industry"].isin(inds)] if inds else uni
    n = sb.slider("Number of stocks", 5, len(pool), min(len(pool), 200))
    mode = sb.radio("Selection", ["First N in file", "Random sample (seeded)"])
    seed = sb.number_input("Random seed", 0, 9999, 42) if mode.startswith("Random") else 42
    symbols = choose_symbols(uni, inds, n, mode, int(seed))
    sb.caption("%d stocks selected" % len(symbols))

    sb.header("Data")
    interval = sb.selectbox("Bar interval", list(MAX_PERIOD), index=1)
    period = sb.text_input("History period", MAX_PERIOD[interval])
    sb.caption("Yahoo limits: 1m about 7 days, 5m/15m/30m about 60 days.")

    sb.header("Screening parameters")
    sb.caption("Fix these BEFORE looking at results; copy them into Table 1.")
    d = ex.Config()
    p = {"ema_short": sb.number_input("EMA short", 2, 200, d.ema_short),
         "ema_long": sb.number_input("EMA long", 3, 400, d.ema_long),
         "macd_fast": sb.number_input("MACD fast", 2, 100, d.macd_fast),
         "macd_slow": sb.number_input("MACD slow", 3, 200, d.macd_slow),
         "macd_signal": sb.number_input("MACD signal", 2, 100, d.macd_signal),
         "rsi_period": sb.number_input("RSI period", 2, 100, d.rsi_period),
         "rsi_lo": sb.number_input("RSI lower bound", 0.0, 50.0, d.rsi_lo),
         "rsi_hi": sb.number_input("RSI upper bound", 50.0, 100.0, d.rsi_hi),
         "confirm_bars": sb.number_input("Confirmation bars K", 1, 10, d.confirm_bars),
         "warmup_bars": sb.number_input("Warm-up bars", 10, 500, d.warmup_bars),
         "min_price": sb.number_input("Min median price (Rs)", 0.0, 10000.0, d.min_price),
         "min_avg_volume": sb.number_input("Min average bar volume", 0.0, 1e9, 10000.0, step=1000.0),
         "forward_windows": [int(x) for x in sb.text_input("Forward windows (bars)", "3,6,12").split(",") if x.strip()]}
    if p["ema_short"] >= p["ema_long"] or p["macd_fast"] >= p["macd_slow"]:
        sb.error("Short/fast periods must be smaller than long/slow periods.")
    return uni, symbols, interval, period, cfg_from_sidebar(p)


def connection_box():
    ok, msg = ex.check_connection()
    (st.success if ok else st.error)(msg)
    return ok


def tab_data(uni, symbols, interval, period, cfg):
    st.subheader("1. Market data")
    if st.button("Test connection to Yahoo"):
        connection_box()
    st.write("Download once, then re-use the saved snapshot for every experiment. The snapshot is also what you "
             "publish for reproducibility.")
    c1, c2 = st.columns(2)
    chunk = c1.number_input("Symbols per download request", 10, 100, 40)
    if c2.button("Download data for the selected stocks", type="primary"):
        if not connection_box():
            st.stop()
        bar = st.progress(0.0, text="Downloading ...")
        close, vol, failed = ex.download_wide([s + ".NS" for s in symbols], interval, period,
                                              chunk=int(chunk), progress=lambda f: bar.progress(f))
        bar.empty()
        if close.empty:
            st.error("No data returned. Actual error: %s" % (ex.LAST_ERROR or "none reported (empty response)"))
            st.caption("Run the check in test_yahoo.py, upgrade yfinance (pip install -U yfinance), or try a smaller "
                       "'Symbols per download request' (for example 10).")
        else:
            tag = datetime.now().strftime("snap_%Y%m%d_%H%M%S_") + interval
            meta = {"downloaded_at": datetime.now().isoformat(timespec="seconds"), "interval": interval,
                    "period": period, "requested": len(symbols), "received": int(close.shape[1]),
                    "failed": failed, "source": "Yahoo Finance via yfinance"}
            meta["complete"] = len(failed) <= 0.05 * len(symbols)
            save_snapshot(close, vol, meta, tag)
            st.success("Saved snapshot %s: %d of %d symbols received." % (tag, close.shape[1], len(symbols)))
            if failed:
                st.warning("No data for: " + ", ".join(failed))
            if not meta["complete"]:
                st.error("More than 5%% of the symbols are missing (%s). Do NOT use this snapshot for the paper: fix the "
                         "connection and download again." % (ex.LAST_ERROR or "network problem"))
    snaps = list_snapshots()
    if not snaps:
        st.info("No snapshot yet. Click the download button.")
        return
    choice = st.selectbox("Snapshot to use", [s.name.replace("_close.csv", "") for s in snaps])
    if st.button("Load snapshot and apply filters"):
        close, vol, meta = read_snapshot(DATA_DIR / (choice + "_close.csv"))
        keep = [c for c in close.columns if c in set(symbols)]
        close, vol = close[keep], vol[keep]
        close, vol, pre = ex.preprocess(close, vol, cfg)
        st.session_state["data"] = {"close": close, "vol": vol, "pre": pre, "meta": meta, "name": choice}
    D = st.session_state.get("data")
    if D:
        pre = D["pre"]
        a, b, c = st.columns(3)
        a.metric("Symbols kept", pre["symbols_kept"])
        b.metric("Bars", pre["bars"])
        c.metric("Sessions", len(np.unique(D["close"].index.normalize().asi8)))
        st.caption("%s to %s | snapshot %s | source: %s" % (pre["first_bar"][:16], pre["last_bar"][:16], D["name"], D["meta"].get("source")))
        if pre["dropped"]:
            with st.expander("%d symbols dropped by the filters" % len(pre["dropped"])):
                st.dataframe(pd.DataFrame({"symbol": list(pre["dropped"]), "reason": list(pre["dropped"].values())}), hide_index=True)


def run_replay(D, cfg, modes, scaling_sizes, uni):
    close = D["close"]
    outdir = RUNS_DIR / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    outdir.mkdir(parents=True)
    engines, closes_by_mode = {}, {}
    bar = st.progress(0.0, text="Running screens ...")
    for i, m in enumerate(modes):
        bar.progress(i / len(modes), text="Running '%s' screen ..." % m)
        engines[m], closes_by_mode[m] = ex.run_replay_mode(m, close, cfg)
    bar.progress(1.0, text="Saving ...")
    close.to_csv(outdir / "data_snapshot_close.csv")
    silent(ex.save_results, str(outdir), engines, closes_by_mode, close.index, cfg, D["pre"])
    if scaling_sizes:
        sc = ex.scaling_benchmark(close, cfg, scaling_sizes)
        sc.to_csv(outdir / "scaling.csv", index=False)
    silent(ex.cmd_report, type("A", (), {"dir": str(outdir)})(), cfg)
    bar.empty()
    st.session_state["replay"] = {"engines": engines, "closes": closes_by_mode, "index": close.index, "cfg": cfg,
                                  "dir": outdir, "close_df": close, "vol": D["vol"], "uni": uni}


def tab_replay(uni, cfg):
    st.subheader("2. Historical replay experiment")
    D = st.session_state.get("data")
    if not D:
        st.info("Load data in tab 1 first.")
        return
    st.write("Bars are fed to the engine one time stamp at a time, so every decision uses only past data. The "
             "gated screen and three single-indicator baselines run on identical data.")
    modes = st.multiselect("Screens to run", ["gated", "ema", "macd", "rsi"], default=["gated", "ema", "macd", "rsi"])
    sc_txt = st.text_input("Scaling benchmark universe sizes (blank = skip)", "10,25,50,100,200")
    est = D["close"].shape[1] * len(D["close"]) * len(modes) / 3e5
    st.caption("Rough run time: about %.0f seconds." % max(est, 1))
    if st.button("Run experiment", type="primary"):
        sizes = [int(x) for x in sc_txt.split(",") if x.strip()]
        run_replay(D, cfg, modes or ["gated"], sizes, uni)
        st.success("Done. Results saved in %s. Open tab 3." % st.session_state["replay"]["dir"])
    R = st.session_state.get("replay")
    if R:
        S = pd.read_csv(R["dir"] / "summary.csv")
        g = S[S["mode"] == "gated"].set_index("metric")["value"] if "gated" in set(S["mode"]) else None
        if g is not None:
            F = R["cfg"].forward_windows[min(1, len(R["cfg"].forward_windows) - 1)]
            a, b, c, d = st.columns(4)
            a.metric("Alerts per session", "%.1f" % g.get("alerts_per_session", np.nan))
            b.metric("Median latency (ms)", "%.3f" % g.get("alert_latency_ms_median", np.nan))
            c.metric("Persistence (next bar)", "%.2f" % g.get("persistence_ratio_next_bar", np.nan))
            d.metric("Alignment @%d bars" % F, "%.1f%%" % g.get("align_F%d_pct" % F, np.nan),
                     "base rate %.1f%%" % g.get("align_F%d_baserate_pct" % F, np.nan), delta_color="off")


def tab_results():
    st.subheader("3. Results and robustness")
    R = st.session_state.get("replay")
    if not R:
        st.info("Run the replay experiment in tab 2 first.")
        return
    cfg, engines, closes, idx = R["cfg"], R["engines"], R["closes"], R["index"]
    F = st.selectbox("Forward window (bars)", list(cfg.forward_windows), index=min(1, len(cfg.forward_windows) - 1))
    S = pd.read_csv(R["dir"] / "summary.csv")
    W = S.pivot_table(index="metric", columns="mode", values="value", aggfunc="first")

    st.markdown("**Screen comparison** (Table 3)")
    pick = ["alerts_per_session", "persistence_ratio_next_bar", "align_F%d_n" % F, "align_F%d_pct" % F,
            "align_F%d_ci95_lo" % F, "align_F%d_ci95_hi" % F, "align_F%d_dayboot_ci95_lo" % F,
            "align_F%d_dayboot_ci95_hi" % F, "align_F%d_baserate_pct" % F, "align_F%d_mean_signed_ret_bps" % F]
    T3 = W.loc[[m for m in pick if m in W.index]].T
    st.dataframe(T3.style.format("{:.2f}"))
    if "align_F%d_pct" % F in W.index:
        ch = pd.DataFrame({"alignment %": W.loc["align_F%d_pct" % F], "base rate %": W.loc["align_F%d_baserate_pct" % F]})
        st.bar_chart(ch)
    st.caption("Read it honestly: if the confidence interval of the gated screen overlaps its base rate, the screen "
               "shows no directional advantage in this sample. Day-bootstrap intervals are the conservative ones.")

    if "gated" in engines:
        A = ex.alerts_with_forward(engines["gated"], closes["gated"], idx, F)
        uni = R["uni"].set_index("Symbol")
        if len(A):
            A["industry"] = A["symbol"].map(uni["Industry"])
            turn = (R["close_df"] * R["vol"].reindex(R["close_df"].index)).mean()
            q = pd.qcut(turn.rank(method="first"), 3, labels=["low liquidity", "mid liquidity", "high liquidity"])
            A["liquidity"] = A["symbol"].map(q.astype(str))
            A["direction"] = np.where(A["dir"] > 0, "bullish", "bearish")
            t1, t2, t3, t4 = st.tabs(["By liquidity", "By industry", "Bullish vs bearish", "Latency"])
            with t1:
                st.dataframe(group_alignment(A, "liquidity"), hide_index=True)
            with t2:
                st.dataframe(group_alignment(A, "industry"), hide_index=True)
            with t3:
                st.dataframe(group_alignment(A, "direction"), hide_index=True)
            with t4:
                st.bar_chart(np.histogram(A["latency_ms"], bins=30)[0])
                st.caption("Replay latency excludes network time. Report live fetch time separately.")
        else:
            st.info("The gated screen produced no alerts with a valid forward window.")

    sc = R["dir"] / "scaling.csv"
    if sc.exists():
        st.markdown("**Scaling** (Table 4)")
        T4 = pd.read_csv(sc).groupby("universe_size")[["cycle_ms_median", "cycle_ms_p95", "us_per_symbol_median"]].median()
        st.dataframe(T4.style.format("{:.3f}"))
        st.line_chart(T4[["cycle_ms_median", "cycle_ms_p95"]])

    with st.expander("Parameter sensitivity (robustness, not tuning)"):
        st.caption("Runs the gated screen for each combination. Fix your main setting first; report this grid as a "
                   "robustness check and do not pick the best-looking row.")
        ema_txt = st.text_input("EMA pairs", "10/30,20/50")
        k_txt = st.text_input("Confirmation K", "1,2,3")
        rsi_txt = st.text_input("RSI bands", "30-70,40-60")
        if st.button("Run sensitivity grid"):
            combos = list(itertools.product([tuple(map(int, x.split("/"))) for x in ema_txt.split(",")],
                                            [int(x) for x in k_txt.split(",")],
                                            [tuple(map(float, x.split("-"))) for x in rsi_txt.split(",")]))
            rows, bar = [], st.progress(0.0)
            for i, ((es, el), k, (lo, hi)) in enumerate(combos):
                c2 = ex.Config(**{**asdict(cfg), "ema_short": es, "ema_long": el, "confirm_bars": k,
                                  "rsi_lo": lo, "rsi_hi": hi})
                eng, cl = ex.run_replay_mode("gated", R["close_df"], c2)
                m = pd.DataFrame(ex.summarize("gated", eng, cl, idx, c2)).set_index("metric")["value"]
                rows.append({"EMA": "%d/%d" % (es, el), "K": k, "RSI band": "%g-%g" % (lo, hi),
                             "alerts/session": m.get("alerts_per_session"), "persistence": m.get("persistence_ratio_next_bar"),
                             "alignment %": m.get("align_F%d_pct" % F), "base rate %": m.get("align_F%d_baserate_pct" % F),
                             "ci95 lo": m.get("align_F%d_ci95_lo" % F), "ci95 hi": m.get("align_F%d_ci95_hi" % F)})
                bar.progress((i + 1) / len(combos))
            G = pd.DataFrame(rows)
            G.to_csv(R["dir"] / "sensitivity_grid.csv", index=False)
            st.dataframe(G.style.format({c: "{:.2f}" for c in G.columns if c not in ("EMA", "K", "RSI band")}))


def tab_live(symbols, interval, cfg):
    st.subheader("4. Live monitoring (market hours)")
    state, msg = market_state()
    (st.success if state == "open" else st.warning)(msg)
    st.write("The monitor runs as a **separate background process**, so it keeps running when you minimize the browser, "
             "switch tabs or close this page. It warms up on 5 days of history, polls after every completed bar, "
             "autosaves after each bar, keeps Windows awake, and finalizes itself at 15:30 IST. This page only "
             "starts it and shows its progress. Start it before 09:15 IST, once per trading day, with the same parameters.")
    D = st.session_state.get("data")
    if D:
        symbols = list(D["close"].columns)
        st.caption("Live universe = the %d securities kept after filtering in tab 1 (same as the replay)." % len(symbols))
    else:
        st.warning("Load data in tab 1 first, so the live universe matches the replay universe.")
    delay = st.number_input("Seconds to wait after the bar closes before polling", 0, 60, 10)
    c1, c2 = st.columns(2)
    if c1.button("Start background monitor", type="primary"):
        if not D:
            st.error("Load data in tab 1 first.")
        elif state == "closed":
            st.error("The market is closed; start the monitor on a trading day before 15:30 IST.")
        elif connection_box():
            folder = start_worker(symbols, interval, cfg, delay)
            st.success("Started. Session folder: %s" % folder.name)
    folders = sorted([p for p in LIVE_DIR.iterdir() if p.is_dir() and p.name.startswith("live_")], reverse=True)
    if not folders:
        st.info("No live session yet.")
        return
    sel = st.selectbox("Session to view", [f.name for f in folders])
    if c2.button("Stop and finalize this session"):
        (LIVE_DIR / sel / "STOP").write_text("stop")
        st.info("Stop requested. The monitor finalizes within a few seconds; click Refresh.")
    st.button("Refresh")
    panel = live_panel
    if hasattr(st, "fragment"):
        try:
            panel = st.fragment(run_every=10)(live_panel)          # auto-refresh every 10 s
        except TypeError:
            panel = live_panel
    panel(str(LIVE_DIR / sel))


def tab_pool(cfg):
    st.subheader("5. Pool live days")
    folders = sorted([p for p in LIVE_DIR.iterdir() if p.is_dir() and (p / "summary.csv").exists()])
    if not folders:
        st.info("No finalized live sessions yet. Finalize each day's session in tab 4.")
        return
    sel = st.multiselect("Sessions to pool", [f.name for f in folders], default=[f.name for f in folders])
    if st.button("Pool selected sessions") and sel:
        out = LIVE_DIR / "pooled"
        silent(ex.cmd_aggregate, type("A", (), {"dirs": ",".join(str(LIVE_DIR / s) for s in sel), "out": str(out)})(), cfg)
        st.dataframe(pd.read_csv(out / "live_summary.csv"), hide_index=True)
        st.caption("These values fill the 'Live sessions' column of Table 2.")


def tab_export():
    st.subheader("6. Export")
    folders = sorted([p for p in list(RUNS_DIR.iterdir()) + list(LIVE_DIR.iterdir()) if p.is_dir()], reverse=True)
    if not folders:
        st.info("Nothing to export yet.")
        return
    f = st.selectbox("Folder", [p.parent.name + "/" + p.name for p in folders])
    path = BASE / f
    st.write("Contents:", ", ".join(sorted(x.name for x in path.iterdir())))
    st.download_button("Download folder as ZIP", zip_folder(path), file_name=path.name + ".zip", mime="application/zip")
    st.caption("Include config.json, preprocessing.json, run_info.json and the data snapshot in your repository "
               "for the Data availability statement.")


def main():
    st.set_page_config(page_title="Screening experiment", layout="wide")
    st.title("Real-time screening system: NIFTY 200 experiment")
    uni, symbols, interval, period, cfg = sidebar()
    tabs = st.tabs(["1 Data", "2 Replay", "3 Results", "4 Live", "5 Pool live days", "6 Export"])
    with tabs[0]:
        tab_data(uni, symbols, interval, period, cfg)
    with tabs[1]:
        tab_replay(uni, cfg)
    with tabs[2]:
        tab_results()
    with tabs[3]:
        tab_live(symbols, interval, cfg)
    with tabs[4]:
        tab_pool(cfg)
    with tabs[5]:
        tab_export()


if __name__ == "__main__":
    main()