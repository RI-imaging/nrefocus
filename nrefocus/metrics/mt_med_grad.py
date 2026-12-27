from .._ndarray_backend import xp
from ._gradient import amplitude_gradient


def metric_med_gradient(rfi, distance, roi=None, **kwargs):
    """Compute median gradient norm of the amplitude

    Notes
    -----
    The absolute value of the gradient is returned.
    """
    return xp.median(amplitude_gradient(rfi, distance, roi)**2)
