from .._ndarray_backend import xp
from ._gradient import amplitude_gradient


def metric_average_gradient(rfi, distance, roi=None, **kwargs):
    """Compute mean average gradient norm of the amplitude

    Notes
    -----
    The absolute value of the gradient is returned.
    """
    return xp.average(amplitude_gradient(rfi, distance, roi)**2)
