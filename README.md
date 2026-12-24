# Freight rate prediction

[Download the 12,000 predictions](https://raw.githubusercontent.com/Ibtisam-Mohammad/freight-rates/main/validation_predictions.csv) · [View CSV](validation_predictions.csv) · [Automated tests](https://github.com/Ibtisam-Mohammad/freight-rates/actions/workflows/check.yml)

How much should a load cost when one endpoint is a city the model has never seen? **1,447 of the 12,000 future loads** have that property. I made it a separate test before choosing the model.

The final CPU model predicts dollars per mile and multiplies by mileage. Its mean absolute error (MAE) averaged **$136.55 per load** across three historical windows, down from $219.34 for a median-by-equipment baseline. The average in three trials with unfamiliar cities was **$108.74**. The future prices are hidden.

## Run

Use Python 3.13 in a clean environment. The tests use synthetic shipments and run without the assessment files.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
```

Put the four original inputs in `data/`. Both the downloaded names and their underscore equivalents work.

```text
data/
  train-test.csv
  validation.csv
  validation-predictions-template.csv
  december-chart-inputs.csv
```

```sh
python run.py
```

The command writes `results/validation_predictions.csv` in template order and `results/december_predictions.csv` with the original chart columns. It never edits the supplied inputs. Use `--data PATH` to read another folder or `--out PATH` to change the destination. Input files and the assessment scorer are kept outside version control.

To reproduce the supplied chart, place the original `score.py` in the project root and run

```sh
python score.py --predictions results/validation_predictions.csv --december-predictions results/december_predictions.csv --output-dir results/scorer_results
```

The scorer checks both files and creates `candidate_december.png`. Spotter computes final accuracy privately.

## Why this model

[freight.py](freight.py) uses pickup, delivery, equipment, distance, weight, weekday and day of month. The learner can distinguish short trips from long hauls while learning a per-mile rate. Dollar predictions are rounded once when written. Unfamiliar categories follow the tree's missing-value path. The 300 missing and 292 negative historical weights are treated as unknown. All labeled prices remain in the experiment.

The December scenario omits the four coordinates, market index and quote signal. Using only shared fields lets the same load receive the same estimate in either file. For example, it avoids having to invent a market quote for a fixed future date.

[run.py](run.py) trains one histogram gradient boosting model with absolute loss. October selected 51 trees during early stopping. The final fit uses all 48,000 January–October rows. The join uses `load_id` only after prediction and rejects missing, extra or duplicate IDs.

## Reproduce the backtests

```sh
python evaluate.py
```

[evaluate.py](evaluate.py) writes `results/backtest.csv` with fold sizes, MAE, RMSE, median absolute error and signed bias (prediction minus actual). All errors are in dollars per load. A lower MAE is better.

| Model | May–Jun | Jul–Aug | Sep–Oct | Mean | New city |
|---|---:|---:|---:|---:|---:|
| Equipment median per mile | 206.18 | 222.73 | 229.10 | 219.34 | 214.05 |
| Shared inputs, total price | 199.57 | 117.74 | 107.93 | 141.75 | 111.55 |
| All inputs, total price | 135.14 | 117.65 | 134.38 | 129.06 | 134.26 |
| All inputs, per mile | 226.68 | 136.51 | 132.97 | 165.39 | 126.54 |
| TabICLv2, shared inputs, total price¹ | 194.26 | 116.03 | 102.45 | 137.58 | 281.39 |
| **Shared inputs, per mile** | **191.48** | **114.99** | **103.17** | **136.55** | **108.74** |

- **Time.** Train through April, June or August and test the following two full months. Tree count is selected on the last month inside each training window, then the trees are refit on the complete history for that window. Each window has equal weight.
- **New cities.** Remove eight cities from both ends of every training lane through August. Score September–October shipments with exactly one withheld endpoint. Starting at indices 0, 3 and 6, take every eighth city from the sorted historical city list. The last column averages the three trial MAEs. The trials can share loads.
- **Tradeoff.** The full total-price model had the lowest mean among the CPU comparisons. Its advantage came from May–June. I selected the shared per-mile model for its lower error in both later windows and the city trials, and because it can price the December scenario directly.
- **Limit.** May–June prices were underquoted by $169.97 on average. September–October median absolute error was $31.87, while RMSE reached $631.46. I would review the largest misses against source quotes and test on a fresh period before deployment. These windows informed model selection.

¹ The optional comparison uses one estimator with a local [TabICLv2 regression checkpoint](https://huggingface.co/jingang/TabICL/blob/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/tabicl-regressor-v2-20260212.ckpt). It was run with `tabicl==2.2.1`, CUDA-enabled PyTorch 2.11 and a 12 GB RTX 3060 in a separate environment. After installing those extras, run `python evaluate.py --tabicl PATH_TO_CHECKPOINT`. The normal CPU commands require no downloaded model or API key.
