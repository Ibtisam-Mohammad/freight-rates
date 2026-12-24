"""A load's price is its mileage times an estimated rate per mile."""

import os
from dataclasses import dataclass

# Small tables are faster without a large OpenMP thread pool.
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

CATEGORIES = ["pickup", "delivery", "equipment"]
SHARED = CATEGORIES + ["distance", "weight", "weekday", "day"]
EXTRA = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "market_index",
    "quote_signal",
]


def read_table(folder, name):
    # The download uses hyphens and the instructions use underscores.
    path = folder / f"{name}.csv"
    if not path.exists():
        path = folder / f"{name.replace('_', '-')}.csv"
    df = pd.read_csv(path)
    if "date" in df:
        df["date"] = pd.to_datetime(df.date, format="%Y-%m-%d", errors="raise")
        if df.date.isna().any() or not (np.isfinite(df.distance) & (df.distance > 0)).all():
            raise ValueError(f"{path.name} requires dates and positive finite distances")
    return df


def features(df, extra=False):
    # Missing and impossible weights take the model's learned missing-value branch.
    x = df.assign(
        weight=df.weight.where(df.weight > 0), weekday=df.date.dt.dayofweek, day=df.date.dt.day
    )
    columns = SHARED + EXTRA if extra else SHARED
    return x[columns].astype({key: "category" for key in CATEGORIES})


def stopping_split(train):
    months = train.date.dt.to_period("M")
    earlier = months < months.max()
    if not earlier.any():
        raise ValueError("Need at least two months to separate early stopping")
    return earlier


@dataclass
class RateModel:
    trees: HistGradientBoostingRegressor
    per_mile: bool
    extra: bool

    def predict(self, rows):
        estimate = self.trees.predict(features(rows, self.extra))
        return estimate * rows.distance.to_numpy() if self.per_mile else estimate


def fit(train, *, per_mile=True, extra=False):
    """Select tree count on the last available month, then refit on all past loads."""
    if train.load_id.isna().any() or not train.load_id.is_unique:
        raise ValueError("Expected unique, non-null training IDs")
    earlier = stopping_split(train)
    x = features(train, extra)
    y = train.posted_rate / train.distance if per_mile else train.posted_rate
    if not (np.isfinite(y) & (y > 0)).all():
        raise ValueError("Expected finite positive training rates")

    trees = HistGradientBoostingRegressor(
        loss="absolute_error",
        categorical_features="from_dtype",
        max_iter=400,
        early_stopping=True,
        random_state=42,
    )
    trees.fit(x[earlier], y[earlier], X_val=x[~earlier], y_val=y[~earlier])
    # Index zero is the no-tree starting score. Higher validation scores are better.
    count = int(np.argmax(trees.validation_score_[1:])) + 1
    trees.set_params(max_iter=count, early_stopping=False).fit(x, y)
    return RateModel(trees, per_mile, extra)
