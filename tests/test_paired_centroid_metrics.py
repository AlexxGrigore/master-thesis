"""Physical-angle checks for the paired blocking calibration report."""

import pathlib
import sys

import numpy as np

sys.path.insert(
    0,
    str(
        pathlib.Path(__file__).resolve().parents[1]
        / "src/one_heliostat_demo/blocking_study"
    ),
)
from report_paired_centroid import angular_errors


def test_exact_angle_units_and_range_invariance():
    """One milliradian remains one milliradian at different target ranges."""
    theta = 0.001
    points = np.array(
        [
            [np.cos(theta), np.sin(theta), 0],
            [100 * np.cos(theta), 100 * np.sin(theta), 0],
        ]
    )
    targets = np.array([[1.0, 0, 0], [100.0, 0, 0]])
    np.testing.assert_allclose(
        angular_errors(points, targets, np.zeros(3)), [1.0, 1.0], atol=1e-10
    )


def test_origin_translation_and_identity():
    """Changing world origin must not change ray angles; identity has zero error."""
    points = np.array([[10.0, 2, 30], [20, 4, 60]])
    targets = np.array([[10.0, 3, 30], [20, 6, 60]])
    offset = np.array([100.0, -35, 80])
    np.testing.assert_allclose(
        angular_errors(points, targets, np.zeros(3)),
        angular_errors(points + offset, targets + offset, offset),
    )
    np.testing.assert_array_equal(
        angular_errors(points, points, np.zeros(3)), [0.0, 0.0]
    )
