import unittest

import numpy as np

from ai_text_detection.block_features import aggregate_block_scores


class BlockThresholdTests(unittest.TestCase):
    def test_threshold_changes_ai_like_block_features(self):
        scores = np.array([0.82, 0.91, 0.97, 0.89, 1.02])
        features_095 = aggregate_block_scores(scores, block_threshold=0.95)
        features_090 = aggregate_block_scores(scores, block_threshold=0.90)

        self.assertEqual(features_095["ai_ratio"], 3 / 5)
        self.assertEqual(features_090["ai_ratio"], 2 / 5)
        self.assertNotEqual(
            features_095["longest_ai_streak"],
            features_090["longest_ai_streak"],
        )

    def test_missing_threshold_is_rejected(self):
        with self.assertRaises(ValueError):
            aggregate_block_scores(np.array([0.8, 0.9]), block_threshold=None)


if __name__ == "__main__":
    unittest.main()
