# Multi-Strategy Quantitative Backtesting Engine

A backtesting framework built from scratch to compare and combine five trading
strategies across a 20 symbol universe spanning roughly 4,000 trading days.

## Overview

The engine implements five distinct signal generating strategies and benchmarks each
on Sharpe Ratio and Net Return. A machine learning layer then uses Linear Regression
over rolling performance features to decide how much weight four of them get on each
day in the evaluation window.

## Strategies Implemented

All five bet on prices coming back: they buy the symbols that have fallen the most
and short the ones that have risen the most.

1. SMA reversal (5 days against 30 days)
2. Rate of Change reversal (7 days)
3. Bollinger Band mean reversion
4. Stochastic Oscillator
5. Weekly reversal

## Method

- Portfolio weights are produced per symbol per day by each strategy.
- The backtester computes daily portfolio returns from close to close price changes,
  compounding a notional balance across the evaluation window.
- Performance is reported as Net Return and Sharpe Ratio, before transaction costs.
- A rolling feature set drives a Linear Regression model. Its predictions set the
  weights of strategies 1 to 4 for each day.

## Files

- `quant_2.py` : the full engine, including the strategy implementations, the
  weight generation logic, the regression model, and the backtester.

## Running

The script expects `train_data.csv` and `cross_val_data.csv` containing `Symbol` and
`Close` columns. Update the paths at the top of the relevant functions to point at
your local copies, then run:

```
python quant_2.py
```

## Tech

Python, pandas, NumPy, scikit-learn.

## Author

Aditya Srikanth, B.E. Computer Science, BITS Pilani.
