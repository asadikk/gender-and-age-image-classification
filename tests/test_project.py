import unittest

import numpy as np
import pandas as pd

from gender_age import data, models
from gender_age.evaluate import compute_metrics
from gender_age.predict import crop_face


class ProjectTests(unittest.TestCase):
    def test_duplicates(self):
        df = pd.DataFrame({"full_path": list("abcde"), "gender": [1, 1, 0, 1, 0], "age": [20, 20, 30, 30, 40]})
        # a/b agree (keep one), c/d conflict (drop both), e is unique
        kept = data.drop_duplicate_images(df, ["x", "x", "y", "y", "z"])
        self.assertEqual(list(kept["full_path"]), ["a", "e"])

    def test_split_is_disjoint_complete_and_repeatable(self):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"id": range(2000), "gender": rng.integers(0, 2, 2000), "age": rng.integers(1, 101, 2000)})
        a, b = data.split(df), data.split(df)
        ids = [i for part in a.values() for i in part["id"]]
        self.assertEqual(sorted(ids), list(range(2000)))
        self.assertTrue(all(a[k].equals(b[k]) for k in a))
        self.assertAlmostEqual(len(a["holdout"]) / 2000, 0.1, delta=0.01)

    def test_metrics(self):
        m = compute_metrics([0, 0, 1, 1], [10, 20, 30, 40], [0.1, 0.9, 0.8, 0.7], [10, 26, 30, 52])
        self.assertEqual(m["gender_accuracy"], 0.75)
        self.assertEqual((m["female_recall"], m["male_recall"]), (0.5, 1.0))
        self.assertEqual((m["age_mae"], m["age_within_5_years"]), (4.5, 0.5))

    def test_crop_past_the_edge_stays_square(self):
        crop = crop_face(np.zeros((50, 80, 3), "uint8"), (-5, -5, 40, 45))
        self.assertEqual(crop.shape[0], crop.shape[1])

    def test_unfreeze(self):
        model = models.build_mobilenet(96, 37.0, 16.0, weights=None)
        before = len(model.trainable_weights)
        models.unfreeze(model)
        self.assertGreater(len(model.trainable_weights), before)
        backbone = model.get_layer("backbone")
        self.assertFalse(backbone.get_layer("Conv1").trainable)
        self.assertFalse(backbone.get_layer("block_16_expand_BN").trainable)
        self.assertTrue(backbone.get_layer("block_16_expand").trainable)


if __name__ == "__main__":
    unittest.main()
