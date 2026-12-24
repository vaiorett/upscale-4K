"""Luma-only multiscale restoration. The original video always supplies Cb, Cr."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)


def blur(y, s):
    r = max(1, round(2.6 * s))
    return cv2.GaussianBlur(y, (r*2+1,)*2, s, borderType=cv2.BORDER_REFLECT_101)


def restore(y, gain=1.0, radius=1.0):
    """Input and output are float32, in studio-range Y code units (16..235).

    Restore fine texture and broader soft transitions separately. Gate on
    *local* band energy, not on the sign of the individual sample. An envelope
    of the original limits overshoot on the bright/dark sides of contrast edges.
    This operator neither synthesizes grain nor moves samples between frames.
    """
    # Suppress one-pixel encoder noise in the high-band correction only.
    # Leave the original pixels intact underneath the correction.
    clean = blur(y, .59*radius)
    fine = blur(y, 1.07*radius)
    soft = blur(y, 1.90*radius)
    low = blur(y, 3.75*radius)
    # Finite bandwidth inverse of a mild blur. Reject very small, isolated
    # fluctuations in otherwise smooth regions, including codec quantisation.
    hi = clean - fine
    med = fine - soft
    broad = soft - low
    activity = cv2.boxFilter(np.abs(hi) + .78*np.abs(med) + .28*np.abs(broad),
                             -1, (7, 7))
    texture = activity * activity
    texture /= texture + .92**2
    # Large steps (windows, subtitles, rim light) need much less local gain.
    protect = 1.0 / (1.0 + .0025*(y - low)**2)
    delta = (1.62*hi + .99*med + .34*broad) * texture * protect
    delta *= gain
    # Smooth limiter. Preserve peaks of genuine thin hairs but don't draw a
    # broad artificial contour beyond their support.
    delta /= np.sqrt(1.0 + (delta/12.0)**2)
    kernel = np.ones((5, 5), np.uint8)
    hi_bound = cv2.dilate(y, kernel)
    lo_bound = cv2.erode(y, kernel)
    extra = np.minimum(4.0, .115*(hi_bound - lo_bound)) * texture
    out = np.maximum(lo_bound - extra, np.minimum(hi_bound + extra, y + delta))
    return np.clip(out, 16.0, 235.0)


def refine(frame, dest, gain, pool=None):
    """Use an antialiased reduction for supersampled model output."""
    h, w = dest
    x = frame
    if x.shape != (h, w):
        x = x.astype(np.float32)
        # Filtering before sampling prevents a dense comb of strands aliasing.
        scale = x.shape[0] / h
        if scale > 1.0:
            x = blur(x, .51 * (scale*scale - 1.0)**.5)
        x = cv2.resize(x, (w, h), interpolation=cv2.INTER_CUBIC)
    radius = min(1., max(.73, min(h,w)/2160.0))
    if pool is None or h < 256:
        return np.rint(restore(x.astype(np.float32, copy=False), gain, radius)).astype(np.uint8)
    # Bound temporary memory even on ultrawide inputs. The largest filter
    # radius is 10 and the energy map adds 3 samples of support per side.
    out = np.empty((h,w), np.uint8)
    band = max(64, min(256, 420000//w))
    def region(i):
        a, b = max(0, i-14), min(i+band+14, h)
        tile = restore(x[a:b].astype(np.float32, copy=False), gain, radius)
        out[i:i+band] = np.rint(tile[i-a:i-a+band]).astype(np.uint8)
    for _ in pool.map(region, range(0, h, band)):
        pass
    return out


def render(src, dst, shape, dest, gray, gain):
    """Read limited gray or I420 and stream a luma endpoint in I420 layout."""
    sh, sw = shape
    h, w = dest
    if min(sh,sw,h,w) <= 0 or any(n%2 for n in (h,w,sh,sw)):
        raise ValueError('需要偶數寬高。')
    stride = sh*sw if gray else sh*sw*3//2
    count, rem = divmod(src.stat().st_size, stride)
    if rem or count < 1:
        raise ValueError('細節輸入沒有完整影格。')
    neutral = bytes([128]) * (h*w//2)
    n = min(4, os.cpu_count() or 1)
    with src.open('rb') as inp, dst.open('xb') as out, ThreadPoolExecutor(n) as pool:
        for i in range(count):
            buf = inp.read(stride)
            if len(buf) != stride:
                raise ValueError('細節輸入提前結束。')
            y = np.frombuffer(buf, np.uint8, sh*sw).reshape(sh, sw)
            out.write(refine(y, dest, gain, pool))
            out.write(neutral)
            if i % max(1, count//100) == 0 or i+1 == count:
                print(f'progress={(i+1)/count:.6f} 紋理精修　{i+1}/{count}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('src', type=Path)
    p.add_argument('dst', type=Path)
    p.add_argument('--src-size', type=int, nargs=2, required=True)
    p.add_argument('--dest', type=int, nargs=2, required=True)
    p.add_argument('--gray', action='store_true')
    p.add_argument('--gain', type=float, default=1.)
    a = p.parse_args()
    render(a.src, a.dst, a.src_size, a.dest, a.gray, a.gain)
