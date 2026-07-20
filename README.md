# Multi-Strategy Quantitative Backtesting Engine

A backtesting framework built from scratch to evaluate and dynamically select among
multiple alpha-generating trading strategies across a 20 symbol universe spanning
roughly 4,000 trading days.

## Overview

The engine implements five distinct signal generating strategies and benchmarks each
on Sharpe Ratio and Net Return. A machine learning layer then uses Linear Regression
over rolling performance features to dynamically select the highest performing
strategy for each day in the evaluation window.

## Strategies Implemented

1. SMA crossover
2. Rate of Change momentum
3. Bollinger Band mean reversion
4. Stochastic Oscillator
5. Weekly momentum

## Method

- Portfolio weights are produced per symbol per day by each strategy.
- The backtester computes daily portfolio returns from close to close price changes,
  compounding a notional balance across the evaluation window.
- Performance is reported as Net Return and Sharpe Ratio, both with and without
  transaction costs.
- A rolling feature set drives a Linear Regression selector that switches between
  strategies day by day rather than committing to a single one.

## Files

- `quant_2.py` : the full engine, including the strategy implementations, the
  weight generation logic, the selector, and the backtester.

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
