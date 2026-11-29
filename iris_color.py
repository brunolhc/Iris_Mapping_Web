"""Iris colour classification, shared by both versions of the app.

Two methods can be selected (``IRIS_COLOR_METHOD`` environment variable, or the
``method`` argument of ``EYECOLOR``):

``legacy``    The original criterion: every pixel goes to the nearest of 17
              hand-picked reference colours using the CIE76 distance (plain
              Euclidean distance in CIELAB); the result is then grouped with
              k-means.

``improved``  (default) A criterion closer to human colour perception:

              * pupil and specular highlights are excluded before classifying;
              * the distance is CIEDE2000, with a reduced lightness weight
                (lighting changes L* much more than the iris colour itself);
              * the palette has 8 natural iris colours, and each reference
                colour is defined by an RGB value, so the colour that is shown
                is exactly the colour that is matched.

Only NumPy is required.
"""

import os
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

METHODS = ("legacy", "improved")

# ---------------------------------------------------------------- colour maths
_WHITE = np.array([95.047, 100.0, 108.883])  # D65, 2 degree observer


def rgb_to_lab_array(rgb):
    """sRGB (0-255, shape (..., 3)) -> CIE L*a*b* (D65)."""
    v = np.asarray(rgb, dtype=np.float64) / 255.0
    v = np.where(v > 0.04045, ((v + 0.055) / 1.055) ** 2.4, v / 12.92) * 100.0
    x = v[..., 0] * 0.4124 + v[..., 1] * 0.3576 + v[..., 2] * 0.1805
    y = v[..., 0] * 0.2126 + v[..., 1] * 0.7152 + v[..., 2] * 0.0722
    z = v[..., 0] * 0.0193 + v[..., 1] * 0.1192 + v[..., 2] * 0.9505
    xyz = np.stack([np.round(x, 4), np.round(y, 4), np.round(z, 4)], axis=-1) / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    lab = np.stack([116.0 * f[..., 1] - 16.0,
                    500.0 * (f[..., 0] - f[..., 1]),
                    200.0 * (f[..., 1] - f[..., 2])], axis=-1)
    return np.round(lab, 4)


def delta_e_76(lab1, lab2):
    """CIE76: Euclidean distance in CIELAB. Broadcasts over leading axes."""
    return np.linalg.norm(np.asarray(lab1) - np.asarray(lab2), axis=-1)


def delta_e_2000(lab1, lab2, kL=1.0, kC=1.0, kH=1.0):
    """CIEDE2000 colour difference (Sharma, Wu & Dalal, 2005). Broadcasts over leading axes."""
    lab1, lab2 = np.asarray(lab1, dtype=np.float64), np.asarray(lab2, dtype=np.float64)
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    c_bar = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2.0
    c_bar7 = c_bar ** 7
    g = 0.5 * (1.0 - np.sqrt(c_bar7 / (c_bar7 + 25.0 ** 7)))
    a1p, a2p = (1.0 + g) * a1, (1.0 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    d_lp = L2 - L1
    d_cp = c2p - c1p
    dh = h2p - h1p
    dh = np.where(dh > 180.0, dh - 360.0, dh)
    dh = np.where(dh < -180.0, dh + 360.0, dh)
    cc = c1p * c2p
    dh = np.where(cc == 0.0, 0.0, dh)
    d_hp = 2.0 * np.sqrt(cc) * np.sin(np.radians(dh) / 2.0)

    l_bar = (L1 + L2) / 2.0
    c_barp = (c1p + c2p) / 2.0
    h_sum = h1p + h2p
    h_bar = np.where(np.abs(h1p - h2p) <= 180.0, h_sum / 2.0,
                     np.where(h_sum < 360.0, (h_sum + 360.0) / 2.0, (h_sum - 360.0) / 2.0))
    h_bar = np.where(cc == 0.0, h_sum, h_bar)

    t = (1.0 - 0.17 * np.cos(np.radians(h_bar - 30.0))
         + 0.24 * np.cos(np.radians(2.0 * h_bar))
         + 0.32 * np.cos(np.radians(3.0 * h_bar + 6.0))
         - 0.20 * np.cos(np.radians(4.0 * h_bar - 63.0)))
    d_theta = 30.0 * np.exp(-(((h_bar - 275.0) / 25.0) ** 2))
    c_barp7 = c_barp ** 7
    r_c = 2.0 * np.sqrt(c_barp7 / (c_barp7 + 25.0 ** 7))
    s_l = 1.0 + 0.015 * (l_bar - 50.0) ** 2 / np.sqrt(20.0 + (l_bar - 50.0) ** 2)
    s_c = 1.0 + 0.045 * c_barp
    s_h = 1.0 + 0.015 * c_barp * t
    r_t = -np.sin(np.radians(2.0 * d_theta)) * r_c

    tl, tc, th = d_lp / (kL * s_l), d_cp / (kC * s_c), d_hp / (kH * s_h)
    return np.sqrt(tl ** 2 + tc ** 2 + th ** 2 + r_t * tc * th)


# ------------------------------------------------------------------- palettes
# 'legacy': name -> [LAB reference, RGB display colour] (hand-picked values).
LEGACY_PALETTE = {
    'Black': [(0, 0, 0), (0, 0, 0)],
    'Brown': [(35, 10, 10), (102, 76, 67)],
    'Light Brown': [(50, 20, 20), (158, 105, 86)],
    'Blue': [(50, -30, -50), (0, 15, 204)],
    'Light Blue': [(70, -20, -40), (61, 184, 243)],
    'Green': [(40, -40, 10), (0, 110, 76)],
    'Light Green': [(60, -30, 30), (101, 158, 89)],
    'Hazel': [(45, -20, -20), (29, 117, 139)],
    'Light Hazel': [(65, 10, 20), (185, 151, 122)],
    'Gray': [(35, 0, 0), (82, 82, 82)],
    'Light Gray': [(55, 5, 5), (143, 129, 123)],
    'Amber': [(50, 20, 40), (163, 105, 50)],
    'Light Amber': [(70, 30, 50), (237, 149, 80)],
    'Red': [(30, 50, 40), (141, 13, 10)],
    'Light Red': [(40, 60, 50), (183, 24, 13)],
    'Violet': [(25, 40, -50), (83, 31, 137)],
    'Light Violet': [(35, 50, -40), (132, 41, 148)],
}
_L_NAMES = list(LEGACY_PALETTE)
_L_LAB = np.array([LEGACY_PALETTE[n][0] for n in _L_NAMES], dtype=np.float64)
_L_RGB = np.array([LEGACY_PALETTE[n][1] for n in _L_NAMES], dtype=np.float64)

# 'improved': name -> representative sRGB colour of a natural iris. The CIELAB
# reference is computed from it, so the colour shown is exactly the colour matched.
# These values are hand-picked, not calibrated on labelled photos.
IMPROVED_PALETTE = {
    'Dark Brown': (58, 40, 32),
    'Brown': (98, 66, 46),
    'Light Brown': (141, 98, 62),
    'Amber': (176, 122, 50),
    'Hazel': (125, 104, 58),
    'Green': (92, 116, 72),
    'Gray': (116, 123, 129),
    'Blue': (84, 120, 168),
}
_I_NAMES = list(IMPROVED_PALETTE)
_I_RGB = np.array([IMPROVED_PALETTE[n] for n in _I_NAMES], dtype=np.float64)
_I_LAB = rgb_to_lab_array(_I_RGB)

# Tunable parameters of the 'improved' method.
LIGHTNESS_WEIGHT = 2.0      # kL in CIEDE2000; >1 makes lightness count less (lighting changes it most)
PUPIL_L_ABS = 10.0          # pixels darker than this L* are pupil/shadow ...
PUPIL_L_REL = 0.5           # ... or darker than this fraction of the iris' median L*
HIGHLIGHT_L_ABS = 80.0      # specular highlight: L* above this ...
HIGHLIGHT_L_OFFSET = 30.0   # ... and above (median L* + this), and nearly colourless:
HIGHLIGHT_C_MAX = 25.0      # chroma below this
MIN_SHARE = 0.01            # colours below 1% of the valid pixels are not reported
MIN_VALID_PIXELS = 30       # fewer usable pixels than this -> error
NUM_CLUSTERS = 6            # k-means clusters of the 'legacy' method


class IrisColorError(ValueError):
    """The iris colour could not be read (too few usable pixels)."""


@dataclass
class IrisColorResult:
    map_rgb: np.ndarray                              # (h, w, 3) int32 palette colours; 0 where not classified
    shares: List[Tuple[str, Tuple[int, int, int], float]]  # (name, display RGB, fraction), most frequent first
    n_pupil: int = 0                                 # pixels excluded as pupil / shadow ('improved' only)
    n_highlight: int = 0                             # pixels excluded as specular highlight ('improved' only)
    n_valid: int = 0                                 # pixels that were classified


def default_method():
    method = os.environ.get("IRIS_COLOR_METHOD", "improved").strip().lower()
    return check_method(method)


def check_method(method):
    if method not in METHODS:
        raise ValueError(f"Unknown iris colour method {method!r}; choose one of {METHODS}.")
    return method


def _nearest(lab_pixels, palette_lab, distance, chunk=10000):
    """Index of the closest palette colour for each pixel; chunked to keep memory low."""
    out = np.empty(len(lab_pixels), dtype=np.int64)
    for start in range(0, len(lab_pixels), chunk):
        part = lab_pixels[start:start + chunk]
        out[start:start + chunk] = distance(part[:, None, :], palette_lab[None, :, :]).argmin(axis=1)
    return out


def weighted_kmeans(points, weights, init, max_iter=100, tol=1e-5):
    """Lloyd's k-means on distinct points that carry multiplicities.

    Same result as running k-means on every pixel, but it works on the few
    distinct palette colours, so SciPy is not needed. Returns (centres, counts).
    """
    centers = np.array(init, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    previous = np.inf
    for _ in range(max_iter):
        dist = np.linalg.norm(points[:, None, :] - centers[None, :, :], axis=2)
        labels = dist.argmin(axis=1)
        distortion = (dist[np.arange(len(points)), labels] * weights).sum() / weights.sum()
        centers = np.array([np.average(points[labels == j], axis=0, weights=weights[labels == j])
                            for j in range(len(centers)) if np.any(labels == j)])
        if abs(previous - distortion) <= tol:
            break
        previous = distortion
    dist = np.linalg.norm(points[:, None, :] - centers[None, :, :], axis=2)
    counts = np.bincount(dist.argmin(axis=1), weights=weights, minlength=len(centers))
    keep = counts > 0
    return centers[keep], counts[keep].astype(np.int64)


# ------------------------------------------------------------------ the methods
def _analyse_legacy(rgb_crop, inside):
    lab_map = np.zeros(rgb_crop.shape, dtype=np.float64)
    map_rgb = np.zeros(rgb_crop.shape, dtype=np.float64)
    if inside.any():
        idx = _nearest(rgb_to_lab_array(rgb_crop[inside]), _L_LAB, delta_e_76)
        lab_map[inside] = _L_LAB[idx]
        map_rgb[inside] = _L_RGB[idx]

    # k-means over the (few) distinct palette colours; the initial centroids are
    # the most frequent colours, which makes the result deterministic.
    pixels = lab_map.reshape(-1, 3)
    uniq, uniq_counts = np.unique(pixels, axis=0, return_counts=True)
    k = min(NUM_CLUSTERS, len(uniq))
    init = uniq[np.argsort(uniq_counts)[::-1][:k]]
    codes, counts = weighted_kmeans(uniq, uniq_counts, init)
    order = np.argsort(counts)[::-1]
    codes, counts = codes[order], counts[order]

    names = [_L_NAMES[int(delta_e_76(_L_LAB, c).argmin())] for c in codes]
    total = sum(int(n) for nm, n in zip(names, counts) if nm != 'Black')
    if total == 0:
        raise IrisColorError("Could not read the iris colours. Check that the eyes are open and well lit.")
    shares = [(nm, tuple(int(v) for v in LEGACY_PALETTE[nm][1]), float("{:.2f}".format(n / total)))
              for nm, n in zip(names, counts) if nm != 'Black']
    return IrisColorResult(map_rgb=map_rgb.astype(np.int32), shares=shares, n_valid=total)


def _dilate(mask):
    """Grow a boolean mask by one pixel (8-neighbourhood)."""
    padded = np.pad(mask, 1)
    out = mask.copy()
    h, w = mask.shape
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            out |= padded[dy:dy + h, dx:dx + w]
    return out


def _analyse_improved(rgb_crop, inside):
    h, w = inside.shape
    lab = rgb_to_lab_array(rgb_crop[inside])
    if len(lab) == 0:
        raise IrisColorError("The iris region is empty.")
    lightness = lab[:, 0]
    chroma = np.hypot(lab[:, 1], lab[:, 2])

    # Reference lightness of the iris: median of the pixels that are not pitch dark.
    lit = lightness[lightness >= PUPIL_L_ABS]
    reference = float(np.median(lit)) if len(lit) else float(np.median(lightness))

    pupil = lightness < max(PUPIL_L_ABS, PUPIL_L_REL * reference)
    highlight = (lightness > max(HIGHLIGHT_L_ABS, reference + HIGHLIGHT_L_OFFSET)) & (chroma < HIGHLIGHT_C_MAX)

    # Highlights have soft edges: grow them by one pixel (inside the iris disc only).
    highlight_2d = np.zeros((h, w), dtype=bool)
    highlight_2d[inside] = highlight
    highlight = (_dilate(highlight_2d) & inside)[inside]

    valid = ~pupil & ~highlight
    if valid.sum() < MIN_VALID_PIXELS:
        raise IrisColorError("Not enough visible iris to read its colour. "
                             "Check that the eyes are open and well lit.")

    idx = _nearest(lab[valid], _I_LAB,
                   lambda a, b: delta_e_2000(a, b, kL=LIGHTNESS_WEIGHT))
    counts = np.bincount(idx, minlength=len(_I_NAMES))

    map_rgb = np.zeros((h, w, 3), dtype=np.int32)
    valid_2d = np.zeros((h, w), dtype=bool)
    valid_2d[inside] = valid
    map_rgb[valid_2d] = _I_RGB[idx].astype(np.int32)

    total = int(counts.sum())
    shares = [(_I_NAMES[i], tuple(int(v) for v in _I_RGB[i]), counts[i] / total)
              for i in np.argsort(counts)[::-1] if counts[i] / total >= MIN_SHARE]
    return IrisColorResult(map_rgb=map_rgb, shares=shares, n_pupil=int(pupil.sum()),
                           n_highlight=int(highlight.sum()), n_valid=total)


def analyse(rgb_crop, inside, method=None):
    """Classify the iris pixels of ``rgb_crop`` (h, w, 3 uint8) that are True in ``inside`` (h, w)."""
    method = check_method(method or default_method())
    rgb_crop = np.asarray(rgb_crop)
    inside = np.asarray(inside, dtype=bool)
    return _analyse_legacy(rgb_crop, inside) if method == "legacy" else _analyse_improved(rgb_crop, inside)
