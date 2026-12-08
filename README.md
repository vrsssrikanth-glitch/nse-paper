# Real-time rule-based screening system for NSE equities

Code and result files for the manuscript *"A Real-Time Decision-Support Screening System Using Technical Indicators: Design and Evaluation"* (R S S Srikanth Vemuri).

The system combines EMA (trend), MACD (momentum) and RSI (strength) states in a deterministic gating rule with temporal confirmation, updates all indicators incrementally, and issues ranked alerts. It is a decision-support aid, not a trading system.

## Files

| File | Purpose |
|---|---|
| `nse_screening_experiment.py` | Screening engine, historical replay, live monitor, baselines, pooling, reporting |
| `streamlit_experiment_app.py` | Streamlit interface for the full experiment |
| `audit_live.py` | Quality audit of live sessions (coverage per trading day) |
| `test_yahoo.py` | Checks the connection to the data source |
| `ind_nifty200list.csv` | NIFTY 200 constituent list used (downloaded 14 November 2026) |
| `results/` | Configuration, preprocessing log, run information and summary tables of the reported runs |

## Install

```
python -m pip install numpy pandas yfinance matplotlib streamlit
```

Tested with Python 3.10.18, NumPy 2.2.6, pandas 2.3.3, yfinance 0.2.66 on Windows.

## Run

```
python -m streamlit run streamlit_experiment_app.py
```

or from the command line:

```
python nse_screening_experiment.py replay --symbols-file nifty_symbols.txt --interval 5m --period 59d --scaling 10,25,50,100,200 --out results_hist
python nse_screening_experiment.py report --dir results_hist
python nse_screening_experiment.py live --symbols-file nifty_symbols.txt --interval 5m --out live_runs/live_YYYYMMDD
python nse_screening_experiment.py aggregate --dirs live_runs/<day1>,live_runs/<day2> --out live_runs/pooled
python audit_live.py
```

## Parameters (fixed before evaluation)

EMA 20/50; MACD 12/26/9; RSI 14 with band 30-70; confirmation K = 2 bars; warm-up 100 bars; minimum median price 10; minimum average bar volume 10,000 shares. See `results/config.json`.

## Data

Raw 5-minute price data come from Yahoo Finance (via `yfinance`) and are **not** redistributed here because of the provider's terms of use. The program downloads them again; Yahoo provides only about 60 days of 5-minute history, so a later download covers different dates. The reported replay covers 19 August to 13 November 2026.

## Citation

See `CITATION.cff`. Archive DOI: <add the Zenodo DOI after the first release>.
