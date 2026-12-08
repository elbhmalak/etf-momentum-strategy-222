# etf-momentum-strategy-222
M222 - Python Project - Enhancing ETF momentum strategies using machine learning and market regime detection.

## Notebook reading guide

For assessment, read the notebooks in the order below. Each notebook keeps its code next to the corresponding saved output and explains the scope and limitations of the experiment.

| Order | Notebook | What to evaluate |
|---|---|---|
| 01 | [Data collection checks](notebooks/01_data_collection_checks.ipynb) | Local input inventory, ETF and benchmark checks, historical macro collection log. The collection cell can overwrite data; reading the saved audit does not require running it. |
| 02A | [Momentum construction](notebooks/02_momentum_strategy.ipynb) | Signals, rankings, classical and dynamic allocations, structural assertions. No performance backtest. |
| 02B | [Descriptive strategy comparisons](notebooks/02_tests.ipynb) | Allocation and gross performance sensitivity to lambda. The historical filename does not denote an automated test suite. |
| 03 | [Macro exploration and classification](notebooks/03_macro_momentum_strategy.ipynb) | Data coverage, retrospective return groups, availability assumptions and chronological classifier evaluation. |
| 04 | [Return prediction](notebooks/04_macro_return_prediction.ipynb) | Sequence of prediction experiments and their limitations. |
| 05 | [Model optimization](notebooks/05_model_optimization.ipynb) | Expanding-window generalization, nested selection and ranking diagnostics. |

The editorial update preserves calculations, execution counts and saved outputs; it does not certify a fresh full run. Some research outputs have no execution count. English reading guidance accompanies the retained French research narratives and figure labels. Notebook 01 expects the working directory to be `notebooks/`; the others support the repository root or `notebooks/`.

The 2017–2025 holdout statements in notebooks 04–05 concern the prediction workflow. Notebook 02B already displays descriptive portfolio performance through 2025, so that period must not be described as unseen across the entire project. Gross performance charts and prediction diagnostics are distinct from a backtest with execution costs.

## Prediction research notebooks

- [04 — Return prediction](notebooks/04_macro_return_prediction.ipynb): the full sequence of macro/financial experiments, including negative results. Training is before 2013; the repeatedly consulted validation period is 2013–2016.
- [05 — Model optimization](notebooks/05_model_optimization.ipynb): expanding windows, learning curves, nested XGBoost regularization and learning to rank. All experiments stay before 2013. No final model or portfolio allocation is selected.

Both notebooks include summaries, saved tables/figures and expandable methodological details. Their explanatory text is in French for the project team. The final 2017–2025 test remains reserved.

### Reproduce the results

1. Install the project dependencies with `python -m pip install -r requirements.txt` (the research environment uses Python 3.12).
2. Provide the original local CSV inputs under `data/raw/`: `etf_prices_daily.csv` and `macro_gdp.csv`, `macro_industrial_production.csv`, `macro_inflation.csv`, `macro_unemployment.csv`, `macro_policy_rates.csv`, `macro_long_term_rates.csv`, `macro_exchange_rates.csv`, `macro_vstoxx.csv`. These inputs are not versioned. A fresh clone supports reading the saved results, but needs these files to execute the notebooks or data-dependent tests. Re-downloaded/revised inputs may change results.
3. Open either notebook with the project Python kernel and run cells in order from a fresh kernel. Start in the repository root or `notebooks/`. Notebook 05 imports shared functions directly and does not execute notebook 04.

Shared logic lives in `src/prediction.py` (data, features, metrics, folds), `src/model_selection.py` (nested selection) and `src/ranking.py` (ranking and uncertainty diagnostics).

Run the research checks from the repository root:

```sh
python -m unittest discover -s tests -p 'test_*.py'
```

Publication lags are assumptions, not verified historical release dates; revised macro vintages are unavailable. Prediction metrics and gross top-minus-bottom spreads are not portfolio returns after execution costs.
