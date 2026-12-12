"""Image-guided road edge measurement along a centerline (pure NumPy, no QGIS).

The cloud model returns centerlines only, not road masks or polygons.  The road surface is recovered here from the
imagery itself: the centerline is resampled at an even spacing and, at every sample, a cross-section is read across
the line in both directions.  The road's own colour is learnt from the pixels around the centerline over a stretch of
the line (a robust median, so cars and markings do not move it); each side's edge is the first point where the
cross-section's colour leaves the road colour for good (more than ``threshold`` robust standard deviations, sustained
for about a pixel).  Widths therefore follow the real surface: they vary along the road, differ left and right when
the centerline is off-centre, and follow curves.

Samples whose edge cannot be seen (the cross-section never leaves the road colour, as across a junction or a car park;
or leaves it before the class's minimum width, as at a car or a shadow; or runs off the image) are not trusted.  Short
runs of them are bridged from the neighbouring measured widths; long runs get the class's fallback width and are
flagged ``estimated`` so the caller can label them.

Pixel coordinates follow ``core.types.Polyline``: (0, 0) is the top-left corner of the top-left pixel, x right, y down.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

PROFILE_STEP_PX = 0.5


@dataclass
class EdgeProfile:
    """Edges measured along one centerline.  ``pts`` (N, 2) samples on the centerline, ``normal`` (N, 2) unit normals
    (side +1 is ``pts + normal * w_pos``), ``w_pos``/``w_neg`` (N,) half-widths in pixels, ``est_pos``/``est_neg``
    (N,) True where the half-width is the fallback, not a measured edge."""

    pts: np.ndarray
    normal: np.ndarray
    w_pos: np.ndarray
    w_neg: np.ndarray
    est_pos: np.ndarray
    est_neg: np.ndarray

    @property
    def detected_fraction(self) -> float:
        n = 2 * len(self.pts)
        return 0.0 if n == 0 else float((~self.est_pos).sum() + (~self.est_neg).sum()) / n

    def side_points(self, side: int) -> np.ndarray:
        w = self.w_pos if side > 0 else -self.w_neg
        return self.pts + self.normal * w[:, None]


def normalise_image(img: np.ndarray) -> np.ndarray:
    """(H, W) or (H, W, C) array of any numeric type -> float32 (H, W, C) stretched to 0..255 per band (2nd-98th
    percentile of the finite values), lightly smoothed (3x3 box) to quiet sensor noise and JPEG blocks.  Non-finite
    values stay NaN."""
    a = np.asarray(img, dtype=np.float32)
    if a.ndim == 2:
        a = a[:, :, None]
    out = np.empty_like(a)
    for c in range(a.shape[2]):
        band = a[:, :, c]
        fin = band[np.isfinite(band)]
        if fin.size == 0:
            out[:, :, c] = np.nan
            continue
        lo, hi = np.percentile(fin, (2, 98))
        scale = 255.0 / (hi - lo) if hi > lo else 1.0
        out[:, :, c] = np.clip((band - lo) * scale, -20, 275)
    return box_blur(out)


def box_blur(a: np.ndarray, r: int = 1) -> np.ndarray:
    """Mean of the finite values over a (2r+1)^2 window, edges replicated; NaN pixels stay NaN (and never spread)."""
    if r <= 0:
        return a
    valid = np.isfinite(a)
    k = 2 * r + 1
    h, w = a.shape[:2]

    def window_sum(x):
        p = np.pad(x, ((r, r), (r, r), (0, 0)), mode="edge")
        cs = np.pad(np.cumsum(np.cumsum(p, axis=0, dtype=np.float64), axis=1), ((1, 0), (1, 0), (0, 0)))
        return cs[k:k + h, k:k + w] - cs[0:h, k:k + w] - cs[k:k + h, 0:w] + cs[0:h, 0:w]

    s = window_sum(np.where(valid, a, 0.0))
    n = window_sum(valid.astype(np.float64))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (s / n).astype(np.float32)
    out[~valid] = np.nan
    return out


def resample(coords: np.ndarray, step: float) -> Tuple[np.ndarray, np.ndarray]:
    """Points every ``step`` along the polyline (both ends kept) and their unit normals (tangent turned +90 degrees,
    the tangent averaged over the neighbouring samples so a kink does not flip it)."""
    c = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
    keep = np.ones(len(c), bool)
    keep[1:] = np.hypot(*np.diff(c, axis=0).T) > 1e-9
    c = c[keep]
    if len(c) < 2:
        return np.empty((0, 2)), np.empty((0, 2))
    seg = np.hypot(*np.diff(c, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    n = max(2, int(np.ceil(total / max(step, 1e-6))) + 1)
    t = np.linspace(0.0, total, n)
    pts = np.column_stack([np.interp(t, s, c[:, 0]), np.interp(t, s, c[:, 1])])
    tan = np.gradient(pts, axis=0)
    if len(tan) >= 3:
        k = np.array([0.25, 0.5, 0.25])
        tan = np.column_stack([np.convolve(np.pad(tan[:, i], 1, mode="edge"), k, "valid") for i in range(2)])
    norm = np.hypot(tan[:, 0], tan[:, 1])
    norm[norm == 0] = 1.0
    tan /= norm[:, None]
    return pts, np.column_stack([-tan[:, 1], tan[:, 0]])


def bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Sample ``img`` (H, W, C) at continuous pixel coordinates; NaN outside the image."""
    h, w, ch = img.shape
    fx, fy = np.asarray(x, np.float64) - 0.5, np.asarray(y, np.float64) - 0.5
    inside = (fx >= 0) & (fy >= 0) & (fx <= w - 1) & (fy <= h - 1)
    fx, fy = np.clip(fx, 0, w - 1), np.clip(fy, 0, h - 1)
    x0, y0 = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    ax, ay = (fx - x0)[..., None], (fy - y0)[..., None]
    v = (img[y0, x0] * (1 - ax) * (1 - ay) + img[y0, x1] * ax * (1 - ay)
         + img[y1, x0] * (1 - ax) * ay + img[y1, x1] * ax * ay)
    v[~inside] = np.nan
    return v


def _rolling(a: np.ndarray, k: int, fn) -> np.ndarray:
    """``fn`` over a centred window of 2k+1 along axis 0, edges replicated."""
    if k <= 0 or len(a) == 0:
        return a.copy()
    pad = [(k, k)] + [(0, 0)] * (a.ndim - 1)
    win = sliding_window_view(np.pad(a, pad, mode="edge"), 2 * k + 1, axis=0)
    return fn(win, axis=-1)


def _first_edge(dist: np.ndarray, offsets: np.ndarray, threshold: float, persist: int) -> np.ndarray:
    """Per row of ``dist`` (N, M): the offset where the colour distance first rises above ``threshold`` and stays
    above it for ``persist`` more samples, interpolated between samples; NaN when it never does (NaN counts as not
    above, so a cross-section that runs off the image before an edge has none)."""
    above = np.nan_to_num(dist, nan=-1.0) > threshold
    n, m = above.shape
    if persist > 0 and m > persist:
        sustained = above[:, : m - persist].copy()
        for k in range(1, persist + 1):
            sustained &= above[:, k: m - persist + k]
    else:
        sustained = above
    has = sustained.any(axis=1)
    idx = np.argmax(sustained, axis=1)
    out = np.full(n, np.nan)
    rows = np.nonzero(has & (idx > 0))[0]
    i = idx[rows]
    # The threshold is crossed on the way up the (smoothed) edge ramp; the edge itself is where the colour changes
    # fastest, so move to the steepest step within a few samples of the crossing.
    span = 2 * (persist + 1)
    d = np.nan_to_num(dist[rows], nan=0.0)
    j = np.clip(i[:, None] + np.arange(-span, span)[None, :], 0, m - 2)
    steps = d[np.arange(len(rows))[:, None], j + 1] - d[np.arange(len(rows))[:, None], j]
    best = j[np.arange(len(rows)), np.argmax(steps, axis=1)]
    out[rows] = 0.5 * (offsets[best] + offsets[best + 1])
    return out


def _fill(w: np.ndarray, ok: np.ndarray, max_gap: int, fallback: float) -> Tuple[np.ndarray, np.ndarray]:
    """Bridge runs of untrusted samples no longer than ``max_gap`` from their measured neighbours (linear); longer
    runs, or every sample when none is trusted, take ``fallback`` and are flagged estimated."""
    n = len(w)
    est = np.zeros(n, bool)
    if not ok.any():
        return np.full(n, fallback, float), np.ones(n, bool)
    idx = np.arange(n)
    out = np.interp(idx, idx[ok], w[ok])
    bad = ~ok
    i = 0
    while i < n:
        if not bad[i]:
            i += 1
            continue
        j = i
        while j < n and bad[j]:
            j += 1
        if j - i > max_gap:
            out[i:j] = fallback
            est[i:j] = True
        i = j
    return out, est


def measure(img: np.ndarray, coords_px: np.ndarray, min_hw: float, max_hw: float, fallback_hw: float,
            threshold: float = 3.0, step_px: float = 2.0, max_gap: float = 24.0, colour_window: float = 20.0
            ) -> EdgeProfile:
    """Measure both edges of the road along ``coords_px`` in ``img`` (from ``normalise_image``).

    ``min_hw``/``max_hw``/``fallback_hw``: half-widths in pixels.  ``step_px``: sample spacing along the line.
    ``max_gap``: longest run, in pixels along the line, of edge-less samples bridged from its neighbours.
    ``colour_window``: length along the line, in pixels, over which the road colour is learnt at each sample."""
    pts, nrm = resample(coords_px, step_px)
    n = len(pts)
    if n == 0:
        z = np.empty(0)
        return EdgeProfile(pts, nrm, z, z, z.astype(bool), z.astype(bool))
    max_hw = max(max_hw, min_hw + PROFILE_STEP_PX)
    offsets = np.arange(PROFILE_STEP_PX, max_hw + PROFILE_STEP_PX * 0.5, PROFILE_STEP_PX)

    core_r = max(0.5, 0.4 * min_hw)
    core_off = np.linspace(-core_r, core_r, 5)
    core = bilinear(img, pts[:, None, 0] + nrm[:, None, 0] * core_off, pts[:, None, 1] + nrm[:, None, 1] * core_off)
    k = max(1, int(round(colour_window / (2 * step_px))))
    win = sliding_window_view(np.pad(core, ((k, k), (0, 0), (0, 0)), mode="edge"), 2 * k + 1, axis=0)
    win = np.moveaxis(win, -1, 1).reshape(n, -1, img.shape[2])
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ref = np.nanmedian(win, axis=1)
        mad = np.nanmedian(np.abs(win - ref[:, None, :]), axis=1) * 1.4826
        sigma = np.sqrt(np.nanmean(mad ** 2, axis=1))
        bright = np.nanmean(ref, axis=1)
    sigma = np.maximum(np.nan_to_num(sigma, nan=0.0), np.maximum(6.0, 0.04 * np.nan_to_num(bright, nan=0.0)))
    persist = max(1, int(round(1.0 / PROFILE_STEP_PX)))

    widths = {}
    for side in (1, -1):
        o = offsets * side
        prof = bilinear(img, pts[:, None, 0] + nrm[:, None, 0] * o, pts[:, None, 1] + nrm[:, None, 1] * o)
        with np.errstate(invalid="ignore"):
            dist = np.sqrt(np.mean((prof - ref[:, None, :]) ** 2, axis=2)) / sigma[:, None]
        edge = _first_edge(dist, offsets, threshold, persist)
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(edge) & (edge >= min_hw * 0.999)
        ok &= np.isfinite(ref).all(axis=1)
        # A width far from its neighbours' is a driveway, a parked car or a crossing road: distrust it.
        if ok.sum() >= 3:
            vals = np.where(ok, edge, np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                local = _rolling(vals, max(2, int(round(colour_window / step_px))), np.nanmedian)
            with np.errstate(invalid="ignore"):
                ok &= ~(np.abs(edge - local) > np.maximum(0.35 * local, 2.0))
        w, est = _fill(np.nan_to_num(edge, nan=fallback_hw), ok, int(max_gap / step_px), fallback_hw)
        if len(w) >= 5:
            w = _rolling(w, 2, np.median)
            w = _rolling(w, 1, np.mean)
        widths[side] = (np.clip(w, PROFILE_STEP_PX, max_hw), est)
    (wp, ep), (wn, en) = widths[1], widths[-1]
    return EdgeProfile(pts, nrm, wp, wn, ep, en)


@dataclass
class RoadFit:
    """One road's regularised shape: a constant ``half_width`` and a smooth lateral ``shift`` of the centerline
    (sampled at ``s``, distance along the line; positive = towards the line's left), both in the samples' units."""

    s: np.ndarray
    shift: np.ndarray
    half_width: float
    estimated: bool
    detected_fraction: float


def regularise(s: np.ndarray, w_left: np.ndarray, w_right: np.ndarray, ok_left: np.ndarray, ok_right: np.ndarray,
               min_hw: float, max_hw: float, fallback_hw: float, length: float, smooth_len: float = 6.0,
               grid: float = 1.0, min_detected: float = 0.25) -> RoadFit:
    """Fit one road with straight, parallel edges from the half-widths measured along it.

    The road gets one width (the median of the total widths measured where both edges were seen) so its two edges
    stay exactly parallel; where the line sits off the middle of the road, a lateral shift moves it there.  The shift
    is smoothed over ``smooth_len`` (a rolling median, then two rolling means) so single bad measurements (a car, a
    shadow) do not move it; it can still follow a centerline that wanders, since it is measured from that line.  With fewer than ``min_detected`` of the samples measured on both sides
    the road takes the fallback width, unshifted, and is ``estimated``."""
    s = np.asarray(s, float)
    n_grid = max(2, int(np.ceil(max(length, grid) / grid)) + 1)
    sg = np.linspace(0.0, max(length, 0.0), n_grid)
    both = np.asarray(ok_left, bool) & np.asarray(ok_right, bool)
    frac = float(both.mean()) if len(both) else 0.0
    if len(s) == 0 or both.sum() < max(3, min_detected * len(s)):
        return RoadFit(sg, np.zeros(n_grid), float(fallback_hw), True, frac)
    wl, wr = np.asarray(w_left, float)[both], np.asarray(w_right, float)[both]
    hw = float(np.clip(np.median(wl + wr) / 2.0, min_hw, max_hw))
    off = (wl - wr) / 2.0                                    # the road's middle, measured from the line, to the left
    sb = s[both]
    order = np.argsort(sb, kind="stable")
    sb, off = sb[order], off[order]
    shift = np.interp(sg, sb, off)
    k = max(1, int(round(smooth_len / (2 * grid))))
    if len(sg) > 2 * k + 1:
        shift = _rolling(shift, k, np.median)
        shift = _rolling(shift, k, np.mean)
        shift = _rolling(shift, k, np.mean)
    else:
        shift = np.full(len(sg), float(np.median(off)))
    shift = np.clip(shift, -hw, hw)
    return RoadFit(sg, shift, hw, False, frac)
