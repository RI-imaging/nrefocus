from .._ndarray_backend import xp
from ..roi_handling import is_mask, ROIValueError


def amplitude_gradient(rfi, distance, roi):
    """Compute amplitude gradients at the requested positions."""
    data = xp.abs(rfi.propagate(distance))
    if is_mask(roi):
        if roi.shape != data.shape:
            raise ROIValueError("Mask and field must have the same shape")
        # Boolean indexing flattens the selected samples. Differentiate
        # first so neighbors are defined by the field, not the mask.
        selected = xp.array(xp.gradient(data))[..., roi]
        if not selected.size:
            raise ROIValueError("A mask must select at least one sample")
        return selected

    if roi is not None:
        data = data[roi]
    return xp.array(xp.gradient(data))
