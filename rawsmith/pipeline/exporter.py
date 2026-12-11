import numpy as np
from numba import njit
from exiftool import ExifToolHelper
from turbojpeg import TJSAMP_444, TurboJPEG

_jpeg = TurboJPEG()


@njit(nogil=True, cache=True)
def _floyd_steinberg(rgb):
    h, w, c = rgb.shape
    out = np.empty((h, w, c), np.uint8)
    err = np.zeros((2, w + 2, c), np.float32)
    for y in range(h):
        cur, nxt = y % 2, (y + 1) % 2
        err[nxt, :, :] = 0
        for x in range(w):
            for k in range(c):
                v = rgb[y, x, k] * 255 + err[cur, x + 1, k]
                q = min(255.0, max(0.0, np.floor(v + 0.5)))
                out[y, x, k] = np.uint8(q)
                e = v - q
                err[cur, x + 2, k] += e * 0.4375
                err[nxt, x, k] += e * 0.1875
                err[nxt, x + 1, k] += e * 0.3125
                err[nxt, x + 2, k] += e * 0.0625
    return out


def quantize_8bit(rgb):
    return _floyd_steinberg(np.ascontiguousarray(rgb, dtype=np.float32))


def write_jpeg(path, rgb, quality):
    bgr = np.ascontiguousarray(quantize_8bit(rgb)[..., ::-1])
    path.write_bytes(_jpeg.encode(bgr, quality=quality, jpeg_subsample=TJSAMP_444))


class MetadataCopier:
    def __init__(self):
        self.tool = ExifToolHelper()
        self.tool.run()

    def copy(self, source, dest):
        self.tool.execute(
            "-overwrite_original",
            "-TagsFromFile", str(source),
            "-all:all", "-unsafe",
            "-Orientation=1", "-n",
            str(dest),
        )

    def close(self):
        self.tool.terminate()
