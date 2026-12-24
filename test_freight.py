"""Synthetic tests. No freight files, account or network required."""

import tempfile
import unittest
from pathlib import Path

from freight import SHARED, features, read_table, stopping_split
from evaluate import split
from run import align, generate
import numpy as np
import pandas as pd


def sample():
    i = np.arange(180)
    return pd.DataFrame(
        dict(
            load_id=i,
            pickup=np.where(i % 4, "Bay", "Ash"),
            delivery="Hill",
            distance=100 + i % 50,
            equipment="Van",
            weight=1000,
            date=pd.date_range("2025-01-01", periods=len(i)),
            posted_rate=250 + i % 50,
            quote_signal=42,
        )
    )


class FreightTests(unittest.TestCase):
    def test_input_contract_and_invalid_weights(self):
        rows = sample()
        rows.loc[0, "weight"] = -1200
        rows.loc[1, "weight"] = 0
        x = features(rows)
        self.assertEqual(list(x.columns), SHARED)
        self.assertTrue(x.weight.iloc[:2].isna().all())
        self.assertEqual(x.weekday.iloc[0], 2)
        pd.testing.assert_frame_equal(
            x, features(rows.drop(columns=["posted_rate", "quote_signal", "load_id"]))
        )

    def test_stopping_month_precedes_both_test_months(self):
        past, test = split(sample(), pd.Timestamp("2025-04-01"))
        earlier = stopping_split(past)
        self.assertEqual(set(past[earlier].date.dt.month), {1, 2})
        self.assertEqual(set(past[~earlier].date.dt.month), {3})
        self.assertEqual(set(test.date.dt.month), {4, 5})
        with self.assertRaises(ValueError):
            stopping_split(past[~earlier])

    def test_holdout_excludes_both_directions_and_scores_exactly_one_new_city(self):
        rows = sample()
        rows.loc[[3, 98], "delivery"] = "Ash"
        rows.loc[100, "delivery"] = "Ash"  # Both ends held out.
        past, test = split(rows, pd.Timestamp("2025-04-01"), offset=0)
        self.assertFalse((past[["pickup", "delivery"]] == "Ash").any().any())
        self.assertIn(98, test.index)
        self.assertNotIn(100, test.index)
        self.assertTrue((test.pickup.eq("Ash") ^ test.delivery.eq("Ash")).all())

    def test_join_is_by_id_and_rejects_duplicates_and_missing_ids(self):
        loads = pd.DataFrame({"load_id": ["b", "a"]})
        out = align(loads.iloc[::-1], loads, [20, 10])
        self.assertEqual(out.predicted_rate.tolist(), [10, 20])
        for ids in [["a", "a"], ["a", "c"], ["a", None]]:
            bad = pd.DataFrame({"load_id": ids})
            with self.assertRaises(ValueError):
                align(bad, loads, [20, 10])

    def test_reject_invalid_distance(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            sample().assign(distance=0).to_csv(path / "train-test.csv", index=False)
            with self.assertRaises(ValueError):
                read_table(path, "train_test")

    def test_both_files_unseen_city_and_same_price_for_same_load(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            train = sample()
            loads = train.iloc[:2].drop(columns="posted_rate").copy()
            loads["date"] = ["2025-07-01", "2025-07-02"]
            loads["pickup"] = "Unseen"
            chart = loads.drop(columns=["load_id", "quote_signal"]).assign(predicted_rate=np.nan)
            train.to_csv(path / "train-test.csv", index=False)
            loads.to_csv(path / "validation.csv", index=False)
            chart.to_csv(path / "december_chart_inputs.csv", index=False)
            loads.iloc[::-1][["load_id"]].to_csv(
                path / "validation-predictions-template.csv", index=False
            )
            generate(path, path / "out")
            results = pd.read_csv(path / "out/validation_predictions.csv")
            fixed = pd.read_csv(path / "out/december_predictions.csv")
            self.assertEqual(list(results), ["load_id", "predicted_rate"])
            self.assertEqual(results.load_id.tolist(), [1, 0])
            self.assertEqual(fixed.predicted_rate.tolist(), results.predicted_rate.tolist()[::-1])
            self.assertTrue((fixed.predicted_rate > 0).all())


if __name__ == "__main__":
    unittest.main()
