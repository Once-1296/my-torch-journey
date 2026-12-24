"""Single flowers, bouquets and (animated) fields built from generated heads. No learning, no torch.

The GAN only knows whole flower heads (it was trained on cut-outs), so a scene is assembled: a few
dozen unique heads are generated (runtime.FlowerModel.heads), turned into pixel sprites at whatever size,
tilt and haze the layout needs (SpriteBank), and placed with stems, leaves, grass and wrap drawn as pixel shapes.

    layout = make_layout("field", labels, seed)     # positions, sizes, which head where: fixed per seed
    bank = SpriteBank(heads, style)                 # sprites, cached; bank.restyle(style) when a slider moves
    frame = layout.render(bank, t=0.5)              # RGBA numpy array at layout.size, t = seconds (wind)

Everything is drawn at pixel-art resolution (one image pixel = one art pixel) with Pillow's ImageDraw,
which doesn't anti-alias, so it stays crisp when scaled up with NEAREST. Animated scenes loop every LOOP_SECONDS.
"""
import math

import numpy as np
from PIL import Image, ImageDraw

from config import CLASSES
from imageops import resize_linear
from pixelate import flower_sprite, prepare

SCENES = ["single", "bouquet", "field"]
CANVAS = {"bouquet": (80, 80), "field": (128, 80)}  # (width, height) in art pixels; single = grid x grid
COUNTS = {"single": 1, "bouquet": 9, "field": 30}  # unique heads generated (a field reuses them, mirrored)
LOOP_SECONDS = 4.0
FPS = 12

STEM = (54, 110, 40)
STEM_DARK = (30, 66, 26)
LEAF = (70, 132, 50)
LEAF_LIGHT = (104, 162, 70)
LEAF_DARK = (36, 84, 32)
FILLER = [(246, 244, 236), (226, 222, 210)]
GRASS = [(46, 98, 40), (60, 118, 46), (78, 140, 54), (96, 158, 62)]
GROUND_FAR, GROUND_NEAR = (98, 150, 70), (40, 88, 36)
DEFAULT_HAZE = (176, 204, 214)
WRAPS = {"kraft": ((214, 180, 132), (150, 112, 74)), "white": ((236, 232, 222), (176, 168, 158)),
         "blush": ((236, 190, 196), (176, 124, 134)), "sage": ((176, 196, 164), (112, 136, 104)),
         "navy": ((82, 96, 136), (48, 58, 92))}
RIBBONS = [(190, 50, 60), (214, 170, 60), (242, 242, 242), (122, 72, 152), (62, 112, 172)]
BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16  # ordered dither


def scene_labels(kind, classes, count=None):
    """Class index per unique head. classes: list of names, cycled (one name = one kind of flower,
    several = a mixed bouquet / field)."""
    n = 1 if kind == "single" else count or COUNTS[kind]
    return [CLASSES.index(classes[i % len(classes)]) for i in range(n)]


# ---------- sprites

class SpriteBank:
    """Pixel sprites of the generated heads, made on demand and cached:
    get(head, size, flip, shade, haze, angle). Moving a style slider = restyle(): the expensive
    per-head flattening is kept unless `flatten` itself changed."""
    def __init__(self, heads, style):
        self.heads = heads
        self.style = dict(style)
        self.prepared = {}
        self.sprites = {}
        self.version = 0

    def restyle(self, style):
        if style.get("flatten") != self.style.get("flatten"):
            self.prepared = {}
        self.style = dict(style)
        self.sprites = {}
        self.version += 1

    def prepare_all(self):
        """The slow per-head part (flattening), done ahead of time: the app calls it in its worker thread."""
        for i in range(len(self.heads)):
            self._prepared(i, 0)

    def _prepared(self, i, angle):
        key = (i, angle)
        if key not in self.prepared:
            head = self.heads[i]
            if angle:
                head = head.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=(0, 0, 0))
            self.prepared[key] = prepare(head, self.style.get("flatten", 0.4))
        return self.prepared[key]

    def get(self, i, size, flip=False, shade=1.0, haze=None, angle=0):
        """RGBA PIL image, size x size, binary alpha. shade < 1 darkens (flowers behind others), haze = (rgb, amount)
        blends toward the sky color (far away flowers)."""
        size = int(size)
        angle = int(round(angle / 5) * 5)
        key = (i, size, flip, round(shade, 2), haze, angle)
        if key not in self.sprites:
            s = self.style
            sprite = np.array(flower_sprite(self._prepared(i, angle), size, s["colors"], s["outline"] and size >= 12,
                                            s["sharpness"], s.get("lines", 0.4)))
            if flip:
                sprite = sprite[:, ::-1].copy()
            rgb = sprite[..., :3].astype(np.float32)
            if shade != 1.0:
                rgb *= shade
            if haze is not None:
                color, amount = haze
                rgb = rgb * (1 - amount) + np.array(color, np.float32) * amount
            sprite[..., :3] = rgb.clip(0, 255).astype(np.uint8)
            self.sprites[key] = Image.fromarray(sprite, "RGBA")
        return self.sprites[key]


def paste(canvas, sprite, x, y):
    """Paste a binary-alpha RGBA sprite onto the canvas (PIL images), top-left at (x, y); Pillow clips it."""
    canvas.paste(sprite, (int(x), int(y)), sprite)


def rgba(color):
    return (*color, 255)


def mix(a, b, t):
    return tuple(int(round(a[i] * (1 - t) + b[i] * t)) for i in range(3))


def curve(p0, p1, p2, steps=6):
    """Quadratic Bezier p0 -> p2 bent toward p1, as a list of integer (x, y) points for ImageDraw.line."""
    t = np.linspace(0, 1, steps)[:, None]
    pts = (1 - t) ** 2 * np.array(p0) + 2 * (1 - t) * t * np.array(p1) + t ** 2 * np.array(p2)
    return [tuple(p) for p in np.round(pts).astype(int).tolist()]


def points(pts):
    return [tuple(p) for p in np.round(np.asarray(pts, np.float64)).astype(int).tolist()]


def ellipse_points(cx, cy, rx, ry, angle_deg, n=16):
    """A rotated ellipse as a polygon (ImageDraw.ellipse can't rotate)."""
    a = math.radians(angle_deg)
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    x, y = rx * np.cos(t), ry * np.sin(t)
    return points(np.stack([cx + x * math.cos(a) - y * math.sin(a), cy + x * math.sin(a) + y * math.cos(a)], 1))


def draw_leaf(draw, base, angle_deg, length, width, light=LEAF_LIGHT, mid=LEAF, dark=LEAF_DARK):
    """Pointed two-tone leaf from `base` in direction angle_deg (0 = up, positive = right)."""
    a = math.radians(angle_deg)
    v = np.array([math.sin(a), -math.cos(a)])
    p = np.array([v[1], -v[0]])
    b = np.array(base, np.float64)
    tip = b + v * length
    side1 = b + v * length * 0.45 + p * width
    side2 = b + v * length * 0.45 - p * width
    draw.polygon(points([b, side1, tip, side2]), fill=rgba(mid))
    draw.polygon(points([b, side1, tip]), fill=rgba(light))
    draw.line(points([b, tip]), fill=rgba(dark), width=1)


def value_noise(rng, width, height, cell):
    """Smooth random field in [0, 1] (bilinear upscale of a coarse random grid): for patches of species."""
    gw, gh = width // cell + 2, height // cell + 2
    coarse = rng.random((gh, gw)).astype(np.float32)
    return resize_linear(coarse, (gw * cell, gh * cell))[:height, :width]


# ---------- single

class Single:
    animated = False
    horizon = None

    def __init__(self, labels, seed, grid=32):
        self.size = (grid, grid)

    def render(self, bank, t=0.0, haze=None):
        return np.array(bank.get(0, self.size[0]))


# ---------- bouquet

class Bouquet:
    """Two tiers of heads on a dome (back tier smaller and in shade), tilted outward, over radiating
    leaves and baby's-breath filler, stems curving into one of three wraps: a paper cone, a sleeve,
    or hand-tied with a bow."""
    animated = False
    horizon = None

    def __init__(self, labels, seed, size=CANVAS["bouquet"]):
        rng = np.random.default_rng(seed)
        self.size = W, H = size
        n = len(labels)
        cx = W // 2
        self.gather = (cx, int(H * 0.66))
        self.wrap = rng.choice(["cone", "cone", "sleeve", "tied"])
        self.paper = WRAPS[rng.choice(list(WRAPS))]
        self.ribbon = RIBBONS[rng.integers(len(RIBBONS))]

        order = rng.permutation(n)  # which head goes where
        n_back = n // 2
        heads = []
        for tier, count, y0, dy, spread, sizes, shade in [("back", n_back, 0.23, 0.12, 0.33, (18, 23), 0.8),
                                                         ("front", n - n_back, 0.38, 0.08, 0.27, (22, 27), 1.0)]:
            us = np.linspace(-1, 1, count) if count > 1 else np.zeros(1)
            if tier == "front" and count > 1:
                us = us * (1 - 0.5 / count)  # front heads sit in the gaps of the back tier
            for u in us:
                u += rng.uniform(-0.12, 0.12)
                size = int(rng.integers(*sizes)) + (3 if tier == "front" and abs(u) < 0.3 else 0)  # focal flower
                heads.append(dict(x=cx + u * W * spread + rng.uniform(-1.5, 1.5),
                                  y=H * y0 + (u ** 2) * H * dy + rng.uniform(-1.5, 1.5),
                                  size=size, shade=shade, angle=-u * (24 if tier == "back" else 14) + rng.uniform(-6, 6),
                                  flip=bool(rng.random() < 0.5)))
        for h, i in zip(heads, order):
            h["head"] = int(i)
        self.heads = heads

        # leaves grow out of the stems between the heads and the gather point, not all from one spot
        self.leaves = [dict(angle=a + rng.uniform(-10, 10), length=rng.uniform(13, 19), width=rng.uniform(2.5, 4),
                            start=rng.uniform(0.25, 0.6))
                       for a in rng.permutation(np.linspace(-80, 80, 7))]
        self.fillers = []
        for a in rng.uniform(-70, 70, int(rng.integers(4, 7))):
            r = rng.uniform(28, 36)
            end = (cx + math.sin(math.radians(a)) * r, self.gather[1] - math.cos(math.radians(a)) * r)
            dots = [(end[0] + rng.integers(-3, 4), end[1] + rng.integers(-3, 3)) for _ in range(int(rng.integers(4, 8)))]
            self.fillers.append(dict(end=end, dots=dots))
        self.stem_bend = [rng.uniform(-3, 3) for _ in heads]

    def render(self, bank, t=0.0, haze=None):
        W, H = self.size
        canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        cx, gy = self.gather
        light, dark = self.paper

        if self.wrap == "cone":  # the back sheet of the paper, rising behind the flowers
            back = points([[cx - 6, gy], [cx - W * 0.43, H * 0.17], [cx - W * 0.12, H * 0.06],
                           [cx + W * 0.12, H * 0.06], [cx + W * 0.43, H * 0.17], [cx + 6, gy]])
            draw.polygon(back, fill=rgba(mix(light, dark, 0.7)), outline=rgba(mix(dark, (0, 0, 0), 0.25)))
        for leaf in self.leaves:
            a = math.radians(leaf["angle"])
            r = 30 * leaf["start"]
            draw_leaf(draw, (cx + math.sin(a) * r, gy - math.cos(a) * r), leaf["angle"], leaf["length"], leaf["width"])
        for f in self.fillers:
            draw.line(points([(cx, gy), f["end"]]), fill=rgba(STEM), width=1)
            for i, (x, y) in enumerate(f["dots"]):
                draw.point((int(x), int(y)), fill=rgba(FILLER[i % 2]))
        for h, bend in zip(self.heads, self.stem_bend):
            draw.line(curve((h["x"], h["y"]), ((h["x"] + cx) / 2 + bend, (h["y"] + gy) / 2), (cx, gy)),
                      fill=rgba(STEM), width=1)
        for h in sorted(self.heads, key=lambda h: (h["shade"], h["y"])):  # back tier first, then top to bottom
            s = h["size"]
            paste(canvas, bank.get(h["head"], s, h["flip"], h["shade"], angle=h["angle"]), h["x"] - s // 2, h["y"] - s // 2)

        # stems below the gather point: a bundle with cut ends (visible for "tied", under the paper otherwise)
        for dx in (-2, -1, 0, 1, 2):
            draw.line([(cx + dx // 2, gy), (cx + dx, H - 3)], fill=rgba(STEM if dx % 2 else STEM_DARK), width=1)
        if self.wrap == "cone":
            top, tw, bw = gy - 5, 17, 3
            cone = [(cx - tw, top), (cx + tw, top), (cx + bw, H - 2), (cx - bw, H - 2)]
            draw.polygon(cone, fill=rgba(light))
            draw.polygon([(cx, top), (cx + tw, top), (cx + bw, H - 2), (cx, H - 2)],
                         fill=rgba(mix(light, dark, 0.45)))  # shaded half: the cone is round
            draw.line([(cx - tw // 2, top + 1), (cx - 1, H - 3)], fill=rgba(dark), width=1)  # paper fold
            draw.polygon(cone, outline=rgba(dark))
            self.bow(draw, cx, top + (H - 2 - top) // 2)
        elif self.wrap == "sleeve":
            top, tw, bw = gy - 3, 12, 6
            sleeve = [(cx - tw, top), (cx + tw, top), (cx + bw, H - 2), (cx - bw, H - 2)]
            draw.polygon(sleeve, fill=rgba(light))
            for x in range(cx - tw, cx + tw + 1, 3):  # scalloped top edge
                draw.ellipse([x - 1, top - 1, x + 1, top + 1], fill=rgba(light))
            draw.line([(cx + 4, top + 2), (cx + 2, H - 3)], fill=rgba(mix(light, dark, 0.5)), width=1)
            draw.polygon(sleeve, outline=rgba(dark))
            self.bow(draw, cx, top + 6)
        else:
            self.bow(draw, cx, gy + 4)
        return np.array(canvas)

    def bow(self, draw, x, y):
        r = self.ribbon
        dark = mix(r, (0, 0, 0), 0.4)
        draw.line([(x - 8, y), (x + 8, y)], fill=rgba(r), width=2)  # band
        for side in (-1, 1):
            loop = ellipse_points(x + side * 4, y - 1, 3, 2, side * 20)
            draw.polygon(loop, fill=rgba(r), outline=rgba(dark))
            draw.line([(x, y + 1), (x + side * 4, y + 7)], fill=rgba(r), width=1)  # tails
        draw.rectangle([x - 1, y - 1, x, y + 1], fill=rgba(dark))  # knot


# ---------- field

def sway(t, x, phase, amp, width):
    """Horizontal wind offset in art pixels: a gentle flutter plus a gust that sweeps across the
    field left to right once per loop. Every term repeats every LOOP_SECONDS, so the animation loops."""
    w = 2 * math.pi / LOOP_SECONDS
    flutter = 0.35 * math.sin(2 * w * t + phase) + 0.15 * math.sin(3 * w * t + 1.7 * phase)
    front = (t / LOOP_SECONDS % 1.0) * (width + 90) - 45
    gust = math.exp(-((x - front) / 20) ** 2)
    return amp * (0.25 + flutter + 1.3 * gust)


class Field:
    """Rows of flowers in perspective, from tiny dots at the horizon to big heads cut off by the bottom
    edge, spaced by their size so there are no empty patches. Species grow in patches (smooth noise),
    far rows fade into the sky's haze, grass blades of each row hide the stems of the row behind it.
    Far rows are static (part of the ground layer); nearer ones sway in the wind."""
    animated = True
    STATIC_DEPTH = 0.22  # rows nearer the horizon than this don't move (sway < half a pixel anyway)

    def __init__(self, labels, seed, size=CANVAS["field"], horizon=0.42):
        rng = np.random.default_rng(seed)
        self.size = W, H = size
        self.horizon = hz = int(round(H * horizon))
        classes = sorted(set(labels))
        by_class = {c: [i for i, label in enumerate(labels) if label == c] for c in classes}
        species = value_noise(rng, W + 40, H + 20, cell=18)  # which species grows where
        density = value_noise(rng, W + 40, H + 20, cell=11)

        self.rows = []
        y = hz + 1.0
        while y < H + 10:
            d = (y - hz) / (H - hz)                         # 0 at the horizon, 1 at the bottom edge
            s = 2 + 18 * min(d, 1.1) ** 1.3                 # head size in px
            spacing = max(2.5, s * 1.05)                    # about one head apart: grass shows between them
            flowers, x = [], rng.uniform(-spacing, 0)
            while x < W + spacing:
                ix, iy = int(np.clip(x, 0, W + 39)), int(np.clip(y, 0, H + 19))
                if rng.random() < 0.15 + 0.8 * density[iy, ix] ** 1.5:  # clumps and thinner spots
                    c = classes[min(int(species[iy, ix] * len(classes)), len(classes) - 1)]
                    size = max(2, int(round(s + rng.uniform(-1, 1) * s * 0.12)))
                    flowers.append(dict(x=x + rng.uniform(-0.3, 0.3) * spacing, base=y + rng.uniform(-0.4, 0.4),
                                        size=size, head=int(rng.choice(by_class[c])), flip=bool(rng.random() < 0.5),
                                        phase=rng.uniform(0, 2 * math.pi), stem=s * rng.uniform(0.45, 0.7) + 1,
                                        leaf=int(rng.choice([-1, 1])) if s >= 12 and rng.random() < 0.6 else 0))
                x += spacing * rng.uniform(0.75, 1.2)
            n_blades = int(W / max(1.2, s * 0.28))
            blades = [dict(x=rng.uniform(-2, W + 2), base=y + rng.uniform(0, 1.5),
                           height=max(1, s * rng.uniform(0.25, 0.6)), lean=rng.uniform(-1, 1),
                           color=int(rng.integers(len(GRASS))), phase=rng.uniform(0, 2 * math.pi))
                      for _ in range(n_blades)]
            self.rows.append(dict(y=y, depth=d, size=s, flowers=flowers, blades=blades))
            y += max(1.5, s * 0.45)
        self._static = None

    def haze_for(self, d, haze):
        amount = 0.7 * max(0.0, 1 - d / 0.7) ** 1.3
        return (haze, round(amount * 8) / 8) if amount > 0.02 else None  # 8 levels: keeps the sprite cache small

    def ground(self, haze):
        """Static layer: the ground gradient (ordered dither between bands) + the far rows."""
        W, H = self.size
        hz = self.horizon
        canvas = np.zeros((H, W, 4), np.uint8)  # filled with numpy, then drawn on as a PIL image
        far = mix(GROUND_FAR, haze, 0.45)
        ys = np.arange(hz, H)
        t = ((ys - hz) / max(H - hz - 1, 1)) ** 0.8
        bands = 6
        level = t * (bands - 1)
        lo = np.floor(level).astype(int)
        frac = level - lo
        colors = np.array([mix(far, GROUND_NEAR, i / (bands - 1)) for i in range(bands)], np.uint8)
        for row, y in enumerate(ys):
            up = frac[row] > BAYER[y % 4, np.arange(W) % 4]
            idx = np.minimum(lo[row] + up, bands - 1)
            canvas[y, :, :3] = colors[idx]
            canvas[y, :, 3] = 255
        return Image.fromarray(canvas, "RGBA").copy()  # copy: fromarray images are read-only

    def draw_row(self, canvas, draw, bank, row, t, haze):
        W = self.size[0]
        d = row["depth"]
        amp = 0.4 + 2.6 * min(d, 1.0) if t is not None else 0.0
        h = self.haze_for(d, haze)
        stem_color = rgba(mix(STEM, haze, h[1]) if h else STEM)
        for f in row["flowers"]:
            dx = sway(t, f["x"], f["phase"], amp, W) if t is not None else 0.0
            x, base = f["x"], f["base"]
            top = (x + dx, base - f["stem"] + abs(dx) * 0.25)
            if f["size"] >= 6:
                pts = curve((x, base), (x + dx * 0.3, base - f["stem"] * 0.5), top, steps=5)
                draw.line(pts, fill=stem_color, width=2 if f["size"] >= 20 else 1)
                if f["leaf"]:
                    mid = (x + dx * 0.35, base - f["stem"] * 0.35)
                    draw_leaf(draw, mid, f["leaf"] * 55 + dx * 6, f["size"] * 0.35, max(1.0, f["size"] * 0.1))
            sz = f["size"]
            paste(canvas, bank.get(f["head"], sz, f["flip"], haze=h), round(top[0]) - sz // 2, round(top[1]) - sz // 2)
        grass_h = self.haze_for(d, haze)
        for b in row["blades"]:
            color = GRASS[b["color"]]
            if grass_h:
                color = mix(color, haze, grass_h[1])
            dx = sway(t, b["x"], b["phase"], amp * 0.6, W) if t is not None else 0.0
            x0, y0 = int(round(b["x"])), int(round(b["base"]))
            x1, y1 = int(round(b["x"] + b["lean"] + dx)), int(round(b["base"] - b["height"]))
            draw.line([(x0, y0), (x1, y1)], fill=rgba(color), width=1)

    def render(self, bank, t=0.0, haze=None):
        """t: seconds (None = no wind at all, the still picture). haze: the sky color far flowers fade into."""
        haze = tuple(haze or DEFAULT_HAZE)
        key = (id(bank), bank.version, haze)
        if self._static is None or self._static[0] != key:
            static = self.ground(haze)
            draw = ImageDraw.Draw(static)
            for row in self.rows:
                if row["depth"] < self.STATIC_DEPTH:
                    self.draw_row(static, draw, bank, row, None, haze)
            self._static = (key, static)
        canvas = self._static[1].copy()
        draw = ImageDraw.Draw(canvas)
        for row in self.rows:
            if row["depth"] >= self.STATIC_DEPTH:
                self.draw_row(canvas, draw, bank, row, t, haze)
        return np.array(canvas)


def make_layout(kind, labels, seed, grid=32, horizon=0.42):
    """Positions, sizes and choices for a scene; fixed for a seed, independent of the style."""
    if kind == "single":
        return Single(labels, seed, grid)
    if kind == "bouquet":
        return Bouquet(labels, seed)
    return Field(labels, seed, horizon=horizon)


def frames(layout, bank, haze=None):
    """Every frame of one wind loop (LOOP_SECONDS * FPS RGBA arrays), for GIF export."""
    n = int(LOOP_SECONDS * FPS)
    return [layout.render(bank, i / FPS, haze) for i in range(n)]
