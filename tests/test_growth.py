import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import growth  # noqa: E402
from players import matrices_match, unique_players  # noqa: E402


class Growth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(growth.DATASET)

    def test_one_row_per_player_with_both_values(self):
        self.assertFalse(self.df.duplicated(["player", "team", "age"]).any())
        self.assertTrue((self.df[["value_start", "value_end"]] > 0).all().all())

    def test_features_never_use_the_outcome(self):
        changed = self.df.assign(value_end=1.0)
        pd.testing.assert_frame_equal(growth.features(self.df, True), growth.features(changed, True))

    def test_shuffled_outcomes_give_no_signal(self):
        y = np.log(self.df.value_end / self.df.value_start).to_numpy()
        y = np.random.default_rng(1).permutation(y)
        pred = growth.out_of_sample(growth.features(self.df, True), y, repeats=1)
        self.assertLess(abs(pd.Series(pred).corr(pd.Series(y), method="spearman")), 0.1)

    def test_top_is_ten_percent(self):
        self.assertEqual(len(growth.top(np.arange(200))), 20)

    def test_describe(self):
        d = growth.describe(np.log(np.array([1.5, 1.1, 0.9, 0.5])))
        self.assertEqual((d["rose_pct"], d["rose_20_pct"]), (50.0, 25.0))


class PlayerData(unittest.TestCase):
    def test_price_labels(self):
        labels = set(pd.read_csv(ROOT / "data/final/players_final.csv", usecols=["valuation_status"]).valuation_status)
        self.assertEqual(labels, {"Low price", "Typical price", "High price", "Unknown"})

    def test_namesakes_are_kept_apart_and_transfers_merged(self):
        df = pd.DataFrame({"player": ["Ana", "Ana", "Bo", "Bo"], "birth_year": [1995.0, 1996.0, 2000.0, 2000.0],
                           "adjusted_scouting_score": [50, 60, 10, 20], "team": list("wxyz")})
        out = unique_players(df)
        self.assertEqual(sorted(out.player), ["Ana (1995)", "Ana (1996)", "Bo"])
        self.assertEqual(out.loc[out.player == "Bo", "team"].item(), "z")

    def test_every_player_name_is_unique(self):
        df = unique_players(pd.read_csv(ROOT / "data/final/players_final.csv", low_memory=False))
        self.assertEqual((len(df), df.player.nunique()), (3025, 3025))

    def test_stale_similarity_cache_is_rejected(self):
        df = pd.DataFrame({"player": ["a", "b"], "position_group": ["CB", "CB"]})
        self.assertTrue(matrices_match({"CB": {"indices": [0, 1], "player_names": ["a", "b"]}}, df))
        self.assertFalse(matrices_match({"CB": {"indices": [0, 1], "player_names": ["b", "a"]}}, df))
        self.assertFalse(matrices_match({"CB": {"indices": [0], "player_names": ["a"]}}, df))


if __name__ == "__main__":
    unittest.main()
