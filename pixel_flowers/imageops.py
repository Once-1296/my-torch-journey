"""The few image operations the app needs, in numpy + Pillow only.

OpenCV did all of this before, but its wheel is ~170 MB (it bundles ffmpeg and video codecs) for a
dozen small functions: half the size of the packaged app, and the part most likely to break on
another OS. Masks here are uint8/bool arrays [H, W]; colors are uint8 RGB arrays [H, W, 3].
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# ---------- resizing


def resize(rgb, size, method=Image.Resampling.BICUBIC):
    """uint8 RGB/RGBA array -> resized array, size = (width, height)."""
    return np.asarray(Image.fromarray(rgb).resize(size, method))


def resize_area(a, size):
    """Area-average (box) resize of a float or uint8 array [H, W] or [H, W, C] -> float32, size = (width, height).
    Each output pixel = mean of the input pixels it covers (cv2.INTER_AREA when shrinking)."""
    a = np.asarray(a, np.float32)
    if a.ndim == 2:
        return np.asarray(Image.fromarray(a, "F").resize(size, Image.Resampling.BOX))
    return np.stack([resize_area(a[..., c], size) for c in range(a.shape[2])], axis=2)


def resize_linear(a, size):
    """float [H, W] bilinear resize, size = (width, height)."""
    return np.asarray(Image.fromarray(np.asarray(a, np.float32), "F").resize(size, Image.Resampling.BILINEAR))


# ---------- masks


def _windows(mask, k, pad_value):
    r = k // 2
    padded = np.pad(mask, r, constant_values=pad_value)
    return np.lib.stride_tricks.sliding_window_view(padded, (k, k))


def erode(mask, k=3):
    """Binary/float erosion with a k x k square (outside the image counts as background)."""
    return _windows(mask, k, 0).min(axis=(-2, -1))


def dilate(mask, k=3):
    return _windows(mask, k, 0).max(axis=(-2, -1))


def opening(mask, k=3):
    return dilate(erode(mask, k), k)


def fill_holes(mask):
    """uint8/bool mask -> uint8 0/1 with enclosed holes filled (flood the background from the border)."""
    m = np.pad(np.asarray(mask, bool), 1)
    img = Image.fromarray(np.where(m, 255, 0).astype(np.uint8), "L").copy()  # fromarray is read-only: floodfill
    ImageDraw.floodfill(img, (0, 0), 128)                                       # on it silently does nothing
    return (np.asarray(img)[1:-1, 1:-1] != 128).astype(np.uint8)


def components(mask, max_components=250):
    """Connected regions of a binary mask (4-connectivity) -> (labels [H, W] int32, 0 = background,
    areas [n]). One Pillow flood fill per region, so it's fast for the handful of blobs a flower has."""
    img = Image.fromarray(np.where(np.asarray(mask, bool), 255, 0).astype(np.uint8), "L").copy()  # writable
    areas = []
    for label in range(1, max_components + 1):
        a = np.asarray(img)
        remaining = np.flatnonzero(a == 255)
        if not len(remaining):
            break
        y, x = divmod(int(remaining[0]), a.shape[1])
        ImageDraw.floodfill(img, (x, y), label)
        areas.append(int((np.asarray(img) == label).sum()))
    labels = np.asarray(img).astype(np.int32)
    labels[labels == 255] = 0  # beyond max_components: dropped
    return labels, np.array(areas, np.int64)


# ---------- color


def gaussian_blur(rgb, sigma):
    return np.asarray(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(sigma)))


_RGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                     [0.2126729, 0.7151522, 0.0721750],
                     [0.0193339, 0.1191920, 0.9503041]], np.float32)
_WHITE = np.array([0.95047, 1.0, 1.08883], np.float32)


def rgb_to_lab(rgb):
    """uint8 sRGB [..., 3] -> float32 CIE Lab (L 0..100, a/b about -128..127)."""
    c = np.asarray(rgb, np.float32) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ _RGB2XYZ.T / _WHITE
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def lab_to_rgb(lab):
    lab = np.asarray(lab, np.float32)
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], axis=-1)
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * _WHITE
    c = xyz @ np.linalg.inv(_RGB2XYZ).T
    c = np.where(c > 0.0031308, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055, 12.92 * c)
    return (c * 255).round().clip(0, 255).astype(np.uint8)


def kmeans(points, k, iterations=20, seed=0):
    """k-means++ on [N, D] float points -> (labels [N], centers [k, D]). Deterministic for a seed."""
    rng = np.random.default_rng(seed)
    points = np.asarray(points, np.float32)
    centers = [points[rng.integers(len(points))]]
    for _ in range(1, k):  # k-means++: each new center far from the ones picked so far
        d2 = ((points[:, None] - np.array(centers)[None]) ** 2).sum(-1).min(1)
        if d2.sum() == 0:
            break
        centers.append(points[rng.choice(len(points), p=d2 / d2.sum())])
    centers = np.array(centers)
    k = len(centers)
    for _ in range(iterations):
        labels = ((points[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
        counts = np.bincount(labels, minlength=k)[:, None]
        sums = np.stack([np.bincount(labels, points[:, d], minlength=k) for d in range(points.shape[1])], 1)
        new = np.where(counts > 0, sums / np.maximum(counts, 1), centers)  # an empty cluster keeps its center
        if np.abs(new - centers).max() < 0.25:
            centers = new
            break
        centers = new
    return ((points[:, None] - centers[None]) ** 2).sum(-1).argmin(1), centers


def flatten_colors(rgb, strength):
    """Merge texture into flat regions of color, keeping the edges between them: an iterated bilateral
    filter (each pixel moves toward the neighbours whose color is close to its own; neighbours across a
    strong edge get ~no weight). strength 0..1 sets the radius, the color tolerance and the iterations.
    The same idea as mean-shift filtering, in numpy."""
    if strength <= 0:
        return rgb
    radius = 1 + int(round(2 * strength))
    sigma_color = 6 + 26 * strength
    iterations = 1 + int(round(3 * strength))
    x = rgb.astype(np.float32)
    h, w = x.shape[:2]
    offsets = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)]
    spatial = {o: np.exp(-(o[0] ** 2 + o[1] ** 2) / (2 * (radius * 0.75) ** 2)) for o in offsets}
    for _ in range(iterations):
        padded = np.pad(x, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
        total = np.zeros_like(x)
        weight = np.zeros((h, w, 1), np.float32)
        for dy, dx in offsets:
            n = padded[radius + dy:radius + dy + h, radius + dx:radius + dx + w]
            wgt = spatial[(dy, dx)] * np.exp(-((n - x) ** 2).sum(-1, keepdims=True) / (2 * sigma_color ** 2))
            total += wgt * n
            weight += wgt
        x = total / weight
    return x.round().clip(0, 255).astype(np.uint8)
