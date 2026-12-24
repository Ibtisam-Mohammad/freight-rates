"""Compare complete calendar windows and simulate shipments with one unfamiliar city."""

import argparse
from pathlib import Path

from freight import features, fit, read_table
import numpy as np
import pandas as pd


def split(df, start, offset=None):
    """Form a two-month window. A held city is excluded in both roles during fitting."""
    end = start + pd.DateOffset(months=2)
    past = df[df.date < start]
    test = df[(df.date >= start) & (df.date < end)]
    if offset is not None:
        cities = sorted(set(past.pickup) | set(past.delivery))
        held = cities[offset::8]
        past = past[~(past.pickup.isin(held) | past.delivery.isin(held))]
        test = test[test.pickup.isin(held) ^ test.delivery.isin(held)]
    if past.empty or test.empty or past.date.max() >= test.date.min():
        raise ValueError("Need non-overlapping training and later test rows")
    return past, test


def benchmark(past, test):
    """A dispatcher could quote the historical median per mile for this equipment."""
    rpm = past.posted_rate / past.distance
    medians = rpm.groupby(past.equipment).median()
    return test.distance * test.equipment.map(medians).fillna(rpm.median())


def challenger(past, test, checkpoint):
    """Optional GPU experiment on the same seven inputs. No network requests."""
    from tabicl import TabICLRegressor

    model = TabICLRegressor(
        n_estimators=1,
        batch_size=1,
        device="cuda",
        random_state=42,
        model_path=checkpoint,
        allow_auto_download=False,
    )
    model.fit(features(past), past.posted_rate.to_numpy())
    return model.predict(features(test))


def evaluate(df, checkpoint=None):
    windows = [("May-Jun", 5, None), ("Jul-Aug", 7, None), ("Sep-Oct", 9, None)]
    windows += [(f"New city {label}", 9, offset) for label, offset in zip("ABC", [0, 3, 6])]
    rows = []
    for label, month, offset in windows:
        past, test = split(df, pd.Timestamp(2025, month, 1), offset)
        predictions = {
            "Equipment median": benchmark(past, test),
            "Shared USD": fit(past, per_mile=False).predict(test),
            "Full USD": fit(past, per_mile=False, extra=True).predict(test),
            "Full per mile": fit(past, extra=True).predict(test),
            "Shared per mile": fit(past).predict(test),
        }
        if checkpoint is not None:
            predictions["TabICLv2 USD"] = challenger(past, test, checkpoint)
        for name, values in predictions.items():
            err = np.asarray(values) - test.posted_rate.to_numpy()
            rows.append(
                dict(
                    window=label,
                    model=name,
                    train=len(past),
                    test=len(test),
                    mae=np.abs(err).mean(),
                    rmse=np.sqrt(np.mean(err**2)),
                    median_absolute_error=np.median(np.abs(err)),
                    bias=err.mean(),
                )
            )
        print(f"{label} complete", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--tabicl", type=Path, help="Optional path to local regression weights")
    args = parser.parse_args()
    train = read_table(args.data, "train_test")
    results = evaluate(train, args.tabicl)
    print(results.pivot(index="window", columns="model", values="mae").round(2))
    args.out.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out / "backtest.csv", index=False, float_format="%.6f")
