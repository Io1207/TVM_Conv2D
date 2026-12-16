"""NumPy reference used to check every TVM kernel."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .kernel import ConvShape


def conv2d_ref(data: np.ndarray, weight: np.ndarray, s: ConvShape) -> np.ndarray:
    x = np.pad(data, ((0, 0), (0, 0), (s.pad, s.pad), (s.pad, s.pad)))
    # windows: (N, C, P', Q', R, S), then subsample by stride
    win = sliding_window_view(x, (s.R, s.S), axis=(2, 3))[:, :, :: s.stride, :: s.stride]
    # Accumulate in float64 so the reference itself isn't the source of error.
    return np.einsum("ncpqrs,kcrs->nkpq", win.astype(np.float64),
                     weight.astype(np.float64), optimize=True).astype(data.dtype)


def conv2d_im2col_gemm(data: np.ndarray, weight: np.ndarray, s: ConvShape) -> np.ndarray:
    """Baseline: lower conv to im2col + one BLAS GEMM (how many libraries do it).
    (K, C*R*S) @ (C*R*S, N*P*Q), all in fp32."""
    x = np.pad(data, ((0, 0), (0, 0), (s.pad, s.pad), (s.pad, s.pad)))
    win = sliding_window_view(x, (s.R, s.S), axis=(2, 3))[:, :, :: s.stride, :: s.stride]
    cols = np.ascontiguousarray(win.transpose(1, 4, 5, 0, 2, 3)).reshape(s.C * s.R * s.S, -1)
    out = weight.reshape(s.K, -1) @ cols                       # (K, N*P*Q)
    return out.reshape(s.K, s.N, s.P, s.Q).transpose(1, 0, 2, 3)
