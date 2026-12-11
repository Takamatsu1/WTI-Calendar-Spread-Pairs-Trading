# Statistical Arbitrage on WTI Crude Oil Calendar Swaps

Group project for QF5210, MSc in Quantitative Finance, National University of Singapore, Semester 1 2025/26.

A pairs-trading strategy on NYMEX WTI calendar swaps: find swap maturities whose log prices are cointegrated, trade deviations of their spread, and model the spread's mean and volatility with market factors.

## Approach

1. **Pair selection** – ADF tests confirm each swap price is I(1); Engle–Granger tests (1% level) on 90+ contract months show stable cointegration only at the front of the curve. The universe is narrowed to the 1–6 month swaps (15 distinct pairs).
2. **Ornstein–Uhlenbeck strategy** – The spread `ln P1 − β ln P2` is modelled as an OU process re-estimated daily on a 1-year rolling window. Z-score thresholds trigger entry, exit and stop-loss. The event-driven backtest includes transaction costs, interest on cash and short-borrow costs. Thresholds are tuned by differential evolution to maximise the average Sharpe ratio across walk-forward folds.
3. **ARMAX–GARCHX extension** – The spread's conditional mean (AR(1) with SPY) and conditional variance (GARCH(1,1) with VIX) are forecast one day ahead, and the Z-score is measured against these forecasts (R `rugarch`, called from Python via `rpy2`).

## Results (backtest, Aug 2020 – Dec 2024, XNCW001–XNCW002)

| Model | Annual return | Sharpe | Max drawdown | Trades |
|---|---|---|---|---|
| ARMAX–GARCHX | 31% | 2.4 | −5% | 89 |

Lower drawdowns than the OU baseline at similar returns. Strategy returns across pairs were highly correlated, so a multi-pair portfolio added little diversification.

## Files

| File | Contents |
|---|---|
| `data_preparation.ipynb` | Data cleaning, alignment and train/validation/test split |
| `analysis.ipynb` | Cointegration tests, OU strategy, optimisation, ARMAX–GARCHX backtests |
| `utilities.py` | Backtester, OU estimation, optimiser and performance metrics |
| `armax_garchx.r` | ARMAX–GARCHX fit and forecast (`rugarch`) |
| `presentation.pdf` | Final presentation slides |

## Data

Swap prices come from S&P Global Platts and are licensed, so they are not included. SPY and VIX were downloaded from Yahoo Finance.

## Team

Market Mavericks: Fonyi Mate Sandor, Brandon Hsu, Fan Yicheng, Nobuyasu Takamatsu, Zheng Kangrui

- Cointegrated pair selection: Nobuyasu Takamatsu
- OU strategy: Zheng Kangrui, Fan Yicheng
- ARMAX–GARCHX model: Brandon Hsu, Fonyi Mate Sandor

Original repository: fonyimatesandor/QF5210_Group_Project_MM (private).
