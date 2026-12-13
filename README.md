# Deep Learning in Asset Pricing

Can machine learning predict stock returns better than a simple regression? This project compares linear regression, elastic net, random forest and neural networks on US stocks from 1965 to 2014. The setup follows [Gu, Kelly and Xiu (2020)](https://doi.org/10.1093/rfs/hhaa009), the company characteristics and the preselected inputs follow [Freyberger, Neuhierl and Weber (2020)](https://doi.org/10.1093/rfs/hhz123).

<p align="center">
  <img src="figures/rf_feature_importance_foi.png" alt="Heatmap of random forest feature importance per month from 1990 to 2014 for 13 company characteristics" width="850">
</p>

How much each of 13 company characteristics mattered to the random forest, month by month. On average the change in shares outstanding (`d_shrout`) came first, then the profit margin relative to the industry (`pm_adj`), the distance to the 52-week high (`rel_to_high_price`) and company size (`lme`).

I worked on it between May and October 2021.

## How it works

**Data.** One row per company and month with 62 characteristics such as size, value, momentum and profitability. The panel covers 14,360 companies, on average 2,618 per month.

**Forecast.** For each of the 281 months from December 1990 to April 2014, every model is fitted on about ten years of data before that month and predicts the return of each stock. Hyperparameters are tuned once, on 1965 to 1990.

**Test.** Each month the 10% of stocks with the highest forecast are bought and the 10% with the lowest are sold short, with equal weights.

## Results

Without the smallest 20% of stocks in each month:

| Model | Inputs | Mean monthly return | Sharpe ratio |
| --- | --- | ---: | ---: |
| Linear regression | size, book-to-market, momentum | 0.53% | 0.24 |
| Linear regression | 62 characteristics | 0.33% | 0.14 |
| Linear regression | 11 preselected | 0.29% | 0.07 |
| Elastic net | 62 characteristics | -0.03% | -0.50 |
| Elastic net | 11 preselected | 0.01% | -0.57 |
| Random forest | 11 preselected | 0.28% | 0.09 |
| Neural network | 62 characteristics | 0.35% | 0.28 |
| Neural network | 11 preselected | 0.21% | -0.03 |
| Neural network | 62 characteristics and their products with size | 0.38% | 0.26 |

No model clearly wins. Measured by Sharpe ratio, the neural networks with all inputs end up close to a regression with three variables.

The return is per dollar invested on both sides, so half of long minus short. The Sharpe ratio is annualised, after subtracting the T-bill rate. Trading costs are not included.

**Do not use the table for all stocks** ([`evaluation_table.csv`](results/evaluation_table.csv) and the LaTeX version in `tables`). A check in 2026 showed that seven of its nine prediction files carry the name of another model, so its model names are partly wrong. The check found no such problem in the files behind the table above.

## Limits

- The preselected characteristics come from a paper that used data up to 2014. Models with these inputs, and the scaling of the data, know a little about the future.
- The elastic net often dropped every characteristic, for example in 71 of 281 months in [`ENet_feature_selection_foi.csv`](results/ENet_feature_selection_foi.csv). It then predicts the same return for every stock and the ranking means nothing.
- The Diebold-Mariano tests in the notebooks treat all stocks in a month as independent, so their p-values are far too small.
- The T-bill series has gaps. Months without a rate are missing from the Sharpe ratios.
- The sections on support vector machines and LSTMs have no results.

## Running it

The company data needs a licence for CRSP and Compustat and is not included. The notebooks keep only summary outputs, and the prediction files are left out as well.

You need Python 3.10 and these files in `data/`:

- `firm_data.csv`: one row per company and month with `permno`, `date`, `mm`, `ret`, `prc` and the 62 characteristics listed in notebook 1
- `USREC.csv`: recession indicator from [FRED](https://fred.stlouisfed.org/series/USREC), with its date column renamed to `DATE`

T-bill rates and the S&P 500 are downloaded from Yahoo Finance by notebook 1.

```bash
pip install -r requirements.txt
jupyter lab
```

Then run the notebooks in order:

1. `1_Data_exploration_and_preprocessing.ipynb`
2. `2_Model_estimation.ipynb` for all stocks, or the `-wo_small_cap` version
3. `3_Model_evaluation.ipynb`, or the `-wo_small_cap` version

## Status

Finished in 2021. The notebooks were tidied up for publication in 2026. They run on made-up data with shortened training, but have not been run again on the original data.

## Credits

[`utils/dm_test.py`](utils/dm_test.py) is the [Diebold-Mariano test by John Tsang](https://github.com/johntwk/Diebold-Mariano-Test) under the [MIT licence](utils/LICENSE-dm_test), with one input check switched off. The three-variable baseline goes back to Lewellen (2015).
