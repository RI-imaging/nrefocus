from .._ndarray_backend import xp
from ._gradient import amplitude_gradient


def metric_std_gradient(rfi, distance, roi=None, **kwargs):
    """Compute standard deviation (std) gradient of the amplitude

    Notes
    -----
    The absolute value of the gradient is returned.
    """
    return xp.std(amplitude_gradient(rfi, distance, roi))
