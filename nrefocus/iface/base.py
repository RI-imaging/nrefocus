from abc import ABC, abstractmethod
import warnings
import numexpr as ne
import numbers

from .._ndarray_backend import xp, NDArrayBackendWarning
from .. import metrics
from .. import minimizers
from ..roi_handling import parse_roi


class Refocus(ABC):
    def __init__(self, field, wavelength, pixel_size, medium_index=1.3333,
                 distance=0, kernel="helmholtz", padding=True,
                 input_domain="spatial", output_domain="spatial"):
        r"""
        Parameters
        ----------
        field: complex-valued ndarray
            n-dimensional input field to be refocused.
            1D ``(x)``, 2D ``(y, x)`` and 3D ``(z, y, x)``
            (e.g. 3D stack of 2D images) shapes are accepted. For data >3D,
            the final two dimensions are always assumed to be spatial.
            If an ``n``-dimensional input is provided, the output keeps
            the same shape.
            The interpretation of `field` is controlled by `input_domain`.
        wavelength: float
            Wavelength of the used light [m]
        pixel_size: float
            Pixel size of the input image [m]
        medium_index: float
            Refractive index of the medium, defaults to water
            (1.3333 at 21.5°C)
        distance: float
            Initial focusing distance [m]
        kernel: str
            Propagation kernel, one of

            - "helmholtz": the optical transfer function
              :math:`\exp\left(id\left(\sqrt{k_\mathrm{m}^2 - k_\mathrm{x}^2
              - k_\mathrm{y}^2} - k_\mathrm{m}\right)\right)`
            - "fresnel": paraxial approximation
              :math:`\exp(-id(k_\mathrm{x}^2+k_\mathrm{y}^2)/2k_\mathrm{m})`
        padding: bool
            Whether to perform boundary-padding with linear ramp
        input_domain: str
            Domain of `field`: either ``"spatial"`` or ``"fourier"``.
            When ``"fourier"``, `field` must be in the **fftshifted**
            convention (DC at the centre of the array, as returned by
            :func:`numpy.fft.fftshift`). An ``ifftshift`` is applied
            internally so that ``fft_origin`` matches the unshifted layout
            expected by :func:`numpy.fft.fftfreq`-based kernels.

            .. versionadded:: 0.8.0
        output_domain: str
            Domain of the propagated result: either ``"spatial"`` or
            ``"fourier"``. When ``"fourier"``, the result is returned in
            the **fftshifted** convention (DC at the centre) via an
            ``fftshift`` applied after kernel multiplication so the caller
            receives data in the same convention as the input.

            .. versionadded:: 0.8.0

        """
        super(Refocus, self).__init__()
        if input_domain not in ("spatial", "fourier"):
            raise ValueError(
                "`input_domain` must be 'spatial' or 'fourier'.")
        if output_domain not in ("spatial", "fourier"):
            raise ValueError(
                "`output_domain` must be 'spatial' or 'fourier'.")
        # `input_domain` selects whether `field` is spatial or Fourier data.
        self.input_domain = input_domain
        # `output_domain` selects whether `propagate()` returns the spatial
        # field or the propagated Fourier field.
        self.output_domain = output_domain
        self.wavelength = wavelength
        self.pixel_size = pixel_size
        self.medium_index = medium_index
        self.distance = distance
        self.kernel = kernel
        self.padding = padding
        self.origin = field
        self.backend_check()
        if input_domain == "spatial":
            self.fft_origin = self._init_fft(field, padding)
        else:
            # field is assumed to be in fftshifted convention (DC at centre).
            # ifftshift moves DC back to (0, 0) so fft_origin is in the same
            # unshifted layout that fftfreq-based kernels expect.
            # Only shift the Fourier axes, never the stack axis of (..., y, x)
            axes = (-2, -1) if len(field.shape) >= 2 else None
            self.fft_origin = xp.fft.ifftshift(field, axes=axes)

    @property
    def shape(self):
        """Shape of the internal Fourier representation."""
        return self.fft_origin.shape

    @abstractmethod
    def _init_fft(self, field, padding):
        """Initialize Fourier transform for propagation

        This is where you would compute the initial Fourier transform.
        E.g. for FFTW, you would do planning here.

        Parameters
        ----------
        field: complex-valued ndarray
            Input field to be refocused, shaped ``(y, x)`` or
            ``(..., y, x)``.
        padding: bool
            Whether to perform boundary-padding with linear ramp

        Returns
        -------
        fft_field0: complex-valued ndarray
            Fourier transform of the initial field

        Notes
        -----
        Any subclass should perform padding with
        :func:`nrefocus.pad.padd_add` during initialization.
        """

    @property
    @abstractmethod
    def backend_expected(self):
        """All Refocus subclasses must have this

        .. versionadded:: 0.6.0
        """

    def backend_check(self):
        """
        Warn if the Refocus superclass doesn't match expected backend.
        Raise an Error if the RefocusPyFFTW is used with `numpy` backend.

        .. versionadded:: 0.6.0
        """

        if xp.backend_name() != self.backend_expected:
            msg_corr = (
                "To set the correct ndarray backend, use "
                f"`nrefocus.set_ndarray_backend('{self.backend_expected}')`")

            if self.backend_incompatible:
                msg_err = (
                    f"You cannot use the '{self.backend_incompatible}' "
                    f"ndarray backend with `{self.__class__.__name__}`. ")
                raise NDArrayBackendWarning(msg_err + msg_corr)

            else:
                msg_warn = (
                    f"You are using `{self.__class__.__name__}` with the "
                    f"'{xp.backend_name()}' ndarray backend. This might limit "
                    f"the Refocussing speed. ")
                warnings.warn(msg_warn + msg_corr, NDArrayBackendWarning)

    def autofocus(self, interval, metric="average gradient", minimizer="lmfit",
                  roi=None, minimizer_kwargs=None, ret_grid=False,
                  ret_field=False):
        """Autofocus the initial field

        Parameters
        ----------
        interval: tuple of floats
            Approximate interval to search for optimal focus [m]
        metric: str
            - "average gradient" : average gradient metric of amplitude
            - "rms contrast" : RMS contrast of phase data
            - "spectrum" : sum of filtered Fourier coefficients
            - "std gradient" : standard deviation of gradient of amplitude
            - "med gradient" : median gradient metric of amplitude
        minimizer: str
            - "legacy": custom nrefocus minimizer
            - "legacy_cupy": batched legacy-style minimizer for the CuPy
              backend
            - "lmfit": lmfit-based minimizer (uses :func:`lmfit.minimize
              <lmfit.minimizer.minimize>`); with CuPy, the optimizer runs on
              the CPU and each scalar metric evaluation runs on the GPU.
            - "lmfit_cupy": CuPy-native one-parameter LM refinement for the
              registered metrics (the spectrum metric does not support ROI).
        roi: list or tuple or slice or ndarray
            Region of interest for which the metric will be minimized.
            The axes below use the numpy indexing order.
            Options are:
            list or tuple or numpy indexing array (old behaviour):
                [axis_0_start, axis_1_start, axis_0_end, axis_1_end]
                None can be used if no slicing is desired eg.:
                [None, None, axis_0_end, axis_1_end]
            list or tuple of slices (will be passed directly as is):
                (slice(axis_0_start, axis_0_end),
                 slice(axis_1_start, axis_1_end))
            None
                The entire field will be used.
        minimizer_kwargs: dict
            Any additional keyword arguments for the minimizer
        ret_grid: bool
            return focus positions and metric values of the coarse
            grid search
        ret_field: bool
            return the optimal refocused field for user convenience

        Returns
        -------
        af_distance: float
            Autofocusing distance
        (d_grid, metrid_grid): ndarray
            Coarse grid search values (only if `ret_grid` is True)
        af_field: ndarray
            Autofocused field (only if `ret_field` is True)
        [other]:
            Any other objects returned by `minimizer`; may be definable
            via `minimizer_kwargs` (depends on minimizer)

        """
        # inform the user if the data is the wrong shape
        if self.fft_origin.ndim > 2:
            raise ValueError(
                f"This autofocus method does not work with field stacks of "
                f"greater than 2D. Got {self.fft_origin.ndim}D field with "
                f"shape {self.fft_origin.shape}. If you want to autofocus a "
                f"stack of fields, use the `nrefocus.autofocus_stack` "
                f"function.")
        if minimizer_kwargs is None:
            minimizer_kwargs = {}

        # flip interval for user convenience
        if interval[0] > interval[1]:
            interval = (interval[1], interval[0])

        # construct the correct ROI
        roi = self.parse_roi(roi)

        metric_func = metrics.METRICS[metric]
        minimize_func = minimizers.MINIMIZERS[minimizer]
        af_data = minimize_func(
            rf=self,
            metric_func=metric_func,
            interval=interval,
            roi=roi,
            ret_grid=ret_grid,
            ret_field=ret_field,
            **minimizer_kwargs)
        return af_data

    @staticmethod
    def parse_roi(roi):
        return parse_roi(roi)

    def _evaluate_kernel(self, kx, ky, km, d):
        """Cupy doesn't work with numerical expressions, so we need this"""
        if self.kernel == "helmholtz":
            if xp.is_cupy():
                # cupy doesn't work directly with numexpr
                # unnormalized: exp(i*d*sqrt(km²-kx²-ky²))
                root_km = km ** 2 - kx ** 2 - ky ** 2
                rt0 = root_km > 0
                # multiply by rt0 (filter in Fourier space)
                fstemp = xp.exp(1j * d * (xp.sqrt(root_km * rt0) - km)) * rt0
            else:
                # unnormalized: exp(i*d*sqrt(km²-kx²-ky²))
                root_km = ne.evaluate(
                    "km ** 2 - kx**2 - ky**2",
                    local_dict={"kx": kx, "ky": ky, "km": km})
                rt0 = ne.evaluate("root_km > 0")
                # multiply by rt0 (filter in Fourier space)
                fstemp = ne.evaluate(
                    "exp(1j * d * (sqrt(root_km * rt0) - km)) * rt0",
                    local_dict={"root_km": root_km, "rt0": rt0,
                                "km": km, "d": d})

        elif self.kernel == "fresnel":
            if xp.is_cupy():
                fstemp = xp.exp(-1j * d * (kx ** 2 + ky ** 2) / (2 * km))
            else:
                # unnormalized: exp(i*d*(km-(kx²+ky²)/(2*km))
                fstemp = ne.evaluate(
                    "exp(-1j * d * (kx**2 + ky**2) / (2 * km))",
                    local_dict={"kx": kx, "ky": ky, "km": km, "d": d})
        else:
            raise KeyError(f"Unknown propagation kernel: '{self.kernel}'")
        return fstemp

    def get_kernel(self, distance: float | xp.ndarray):
        """Return the current kernel

        The kernel type `self.kernel` is used
        (see :func:`Refocus.__init__`)

        Returns
        -------
        A scalar distance returns a spatial kernel. A one-dimensional array of
        distances returns kernels with shape ``(n_distances, y, x)`` for
        batched propagation.

        """
        if not isinstance(distance, numbers.Real) and getattr(
                distance, "ndim", None) not in (0, 1):
            raise ValueError("'distance' must be either a scalar "
                             "(float, int, or 0D array) or a 1D array.")

        nm = self.medium_index
        res = self.wavelength / self.pixel_size
        d = (distance - self.distance) / self.pixel_size
        twopi = 2 * xp.pi

        km = twopi * nm / res
        # Spatial axes are always the last two axes: (..., y, x).
        # This allows refocusing batched stacks such as (n, y, x).
        ny = self.fft_origin.shape[-2]
        nx = self.fft_origin.shape[-1]
        kx = (xp.fft.fftfreq(nx) * twopi).reshape(1, -1)
        ky = (xp.fft.fftfreq(ny) * twopi).reshape(-1, 1)
        # A vector of distances adds a leading batch axis, allowing a
        # minimizer to propagate many candidate planes in one FFT call.
        if getattr(d, "ndim", 0):
            d = d.reshape((-1, 1, 1))
            kx = kx.reshape((1, 1, -1))
            ky = ky.reshape((1, -1, 1))
        fstemp = self._evaluate_kernel(kx, ky, km, d)
        return fstemp

    @abstractmethod
    def propagate(self, distance):
        """Propagate the initial field to a certain distance

        Parameters
        ----------
        distance: float
            Absolute focusing distance [m]

        Returns
        -------
        refocused_field: ndarray
            Initial field refocused at `distance`, with the same shape as
            the input field.

        Notes
        -----
        Any subclass should perform padding with
        :func:`nrefocus.pad.pad_rem` during initialization.

        All subclasses follow the same Fourier shift convention when
        `self.output_domain == "fourier"`:
        ``fft_origin`` and the propagation kernel are both in unshifted
        layout (DC at index 0, matching :func:`numpy.fft.fftfreq`).
        When ``output_domain="fourier"``, subclasses must apply
        ``fftshift`` before returning so the result is in the fftshifted
        convention (DC at centre), consistent with ``input_domain`` and with
        :func:`qpretrieve.fourier.FourierFieldArtifact.finalize`.
        """
