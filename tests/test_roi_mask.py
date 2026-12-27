from types import SimpleNamespace

import numpy as np
import pytest

import nrefocus
from nrefocus.metrics import METRICS
from nrefocus.roi_handling import parse_roi, ROIValueError


@pytest.mark.parametrize("metric, expected", [
    ("average gradient", 6.5),
    ("med gradient", 6.5),
    ("std gradient", 0.5),
])
def test_gradient_mask(metric, expected):
    # The two gradient components are 2 and 3 at every pixel, regardless
    # of the distances between the selected pixels.
    row, col = np.indices((4, 5))
    field = 1. + 2 * row + 3 * col
    mask = row == col
    mask[3, 1] = True
    rf = SimpleNamespace(propagate=lambda distance: field)
    assert METRICS[metric](rf, 0, roi=mask) == pytest.approx(expected)


@pytest.mark.parametrize("shape", [(5,), (3, 5), (2, 3, 5)])
def test_gradient_mask_single_point(shape):
    # At x=2 the derivative of x**2 is 4. A single sample by itself
    # would not have enough neighbors to compute a gradient.
    field = np.broadcast_to(np.arange(5.)**2, shape)
    mask = np.zeros(shape, dtype=bool)
    mask.flat[2] = True
    rf = SimpleNamespace(propagate=lambda distance: field)
    result = METRICS["average gradient"](rf, 0, roi=mask)
    assert result == pytest.approx(16 / len(shape))


def test_autofocus_mask(cell_field):
    rf = nrefocus.RefocusNumpy(field=cell_field, wavelength=647e-9,
                               pixel_size=0.139e-6)
    mask = np.ones(cell_field.shape, dtype=bool)
    interval = (-5e-6, 5e-6)
    expected = rf.autofocus(interval)
    actual = rf.autofocus(interval, roi=mask)
    assert np.isclose(actual, expected, atol=0, rtol=1e-4)


def test_empty_mask():
    mask = np.zeros((3, 4), dtype=bool)
    with pytest.raises(ROIValueError):
        parse_roi(mask)
    rf = SimpleNamespace(propagate=lambda distance: np.ones(mask.shape))
    with pytest.raises(ROIValueError):
        METRICS["average gradient"](rf, 0, roi=mask)


def test_wrong_mask_shape():
    rf = SimpleNamespace(propagate=lambda distance: np.ones((3, 4)))
    with pytest.raises(ROIValueError):
        METRICS["average gradient"](rf, 0, roi=np.ones(3, dtype=bool))
