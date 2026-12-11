import math

import mlx.core as mx
import numpy as np

from rawsmith.models.adaptive_lut import LOG_GAIN, SHOULDER_KNEE


def apply_lut_mlx(lut, linear):
    """lut: (3,D,D,D) indexed [b,g,r]; linear: (H,W,3) float32 linear RGB. Returns graded (H,W,3)."""
    size = lut.shape[-1]
    table = mx.array(np.ascontiguousarray(lut.transpose(1, 2, 3, 0)).reshape(-1, 3))
    x = mx.log1p(LOG_GAIN * mx.maximum(mx.array(linear), 0)) / math.log1p(LOG_GAIN)
    pos = mx.clip(x, 0, 1) * (size - 1)
    lo = mx.minimum(mx.floor(pos), size - 2)
    frac = pos - lo
    lo = lo.astype(mx.int32)
    r0, g0, b0 = lo[..., 0], lo[..., 1], lo[..., 2]
    fr, fg, fb = frac[..., 0:1], frac[..., 1:2], frac[..., 2:3]
    out = mx.zeros(linear.shape, mx.float32)
    for db in (0, 1):
        wb = fb if db else 1 - fb
        for dg in (0, 1):
            wg = fg if dg else 1 - fg
            for dr in (0, 1):
                wr = fr if dr else 1 - fr
                idx = ((b0 + db) * size + (g0 + dg)) * size + (r0 + dr)
                out = out + table[idx] * (wb * wg * wr)
    knee = SHOULDER_KNEE
    rolled = knee + (1 - knee) * mx.tanh((out - knee) / (1 - knee))
    return np.array(mx.maximum(mx.where(out > knee, rolled, out), 0))
