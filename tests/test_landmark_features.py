"""Unit tests for src/landmark_features.py."""

import math
from types import SimpleNamespace
import unittest

import numpy as np

from src.landmark_features import (
    ASL_STATIC_CLASSES,
    LandmarkFeatureError,
    NUM_FEATURES,
    extract_landmark_features,
)


def _sample_landmarks(
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: float = 1.0,
) -> list[SimpleNamespace]:
    """Create 21 deterministic synthetic landmarks with optional shift and scale."""
    ox, oy, oz = offset
    points = []
    for idx in range(21):
        # Wrist (idx=0) is at (0, 0, 0) before offset; fingers fan out deterministically.
        x = ox + scale * (0.02 * idx)
        y = oy + scale * (0.01 * (idx % 5))
        z = oz + scale * (-0.005 * (idx % 3))
        points.append(SimpleNamespace(x=x, y=y, z=z))
    return points


class TestLandmarkFeatures(unittest.TestCase):
    """Tests for 63-feature wrist-relative and scale-normalized extraction."""

    def test_asl_static_classes_excludes_j_and_z(self) -> None:
        self.assertEqual(len(ASL_STATIC_CLASSES), 24)
        self.assertNotIn("J", ASL_STATIC_CLASSES)
        self.assertNotIn("Z", ASL_STATIC_CLASSES)

    def test_feature_vector_length_and_finiteness(self) -> None:
        features = extract_landmark_features(_sample_landmarks())
        self.assertEqual(features.shape, (NUM_FEATURES,))
        self.assertTrue(np.all(np.isfinite(features)))
        # Wrist (first 3 values) should be centered at 0
        np.testing.assert_allclose(features[:3], [0.0, 0.0, 0.0], atol=1e-9)

    def test_translation_invariance(self) -> None:
        base = extract_landmark_features(_sample_landmarks(offset=(0.1, 0.2, 0.0)))
        shifted = extract_landmark_features(_sample_landmarks(offset=(0.75, -0.4, 0.3)))
        np.testing.assert_allclose(base, shifted, atol=1e-7)

    def test_scale_normalization(self) -> None:
        small = extract_landmark_features(_sample_landmarks(scale=0.5))
        large = extract_landmark_features(_sample_landmarks(scale=3.25))
        np.testing.assert_allclose(small, large, atol=1e-7)

    def test_invalid_landmarks_raise(self) -> None:
        with self.assertRaises(LandmarkFeatureError):
            extract_landmark_features(None)  # type: ignore[arg-type]

        with self.assertRaises(LandmarkFeatureError):
            extract_landmark_features(_sample_landmarks()[:20])

        bad_nan = _sample_landmarks()
        bad_nan[5].x = math.nan
        with self.assertRaises(LandmarkFeatureError):
            extract_landmark_features(bad_nan)

        zero_scale = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(21)]
        with self.assertRaises(LandmarkFeatureError):
            extract_landmark_features(zero_scale)


if __name__ == "__main__":
    unittest.main()
