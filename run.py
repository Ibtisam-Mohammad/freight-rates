"""Predict both input files with one estimator. Leave the supplied files untouched."""

import argparse
from pathlib import Path

from freight import fit, read_table
import numpy as np


def align(template, loads, prices):
    """Use the template's ID order even when the feature rows have been shuffled."""
    for table in (loads, template):
        ids = table["load_id"]
        if ids.isna().any() or not ids.is_unique:
            raise ValueError("Expected unique, non-null load IDs")
    if set(template.load_id) != set(loads.load_id):
        raise ValueError("Prediction template and load IDs do not match")
    lookup = dict(zip(loads.load_id, prices, strict=True))
    return template[["load_id"]].assign(predicted_rate=template.load_id.map(lookup))


def generate(data, out):
    train = read_table(data, "train_test")
    loads = read_table(data, "validation")
    template = read_table(data, "validation_predictions_template")
    chart = read_table(data, "december_chart_inputs")
    if train.date.max() >= min(loads.date.min(), chart.date.min()):
        raise ValueError("Training dates must precede the prediction period")
    model = fit(train)
    orders = align(template, loads, model.predict(loads))
    december = chart.assign(predicted_rate=model.predict(chart))
    for table in (orders, december):
        values = table.predicted_rate.round(2)
        if not (np.isfinite(values) & (values > 0)).all():
            raise ValueError("Nonpositive or nonfinite rate after rounding")
        table["predicted_rate"] = values

    out.mkdir(parents=True, exist_ok=True)
    orders.to_csv(out / "validation_predictions.csv", index=False, float_format="%.2f")
    december.to_csv(out / "december_predictions.csv", index=False, date_format="%Y-%m-%d")
    print(f"{model.trees.n_iter_} trees from {len(train):,} labeled loads")
    print(f"Wrote {len(orders):,} predictions and {len(december)} chart rows to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    generate(args.data, args.out)
