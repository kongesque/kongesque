"""
kit.py — palette, glyphs and print finishing for the banner.

Ground and ink come from kongesque.com (#151716 / #E6E4DF). The teal is the
site's accent (#2B9EA8), which sits close to the OIII emission line; rust stands
in for H-alpha. That pairing is the narrowband "HOO" palette astronomers use,
so the colour is borrowed from observation, not from a gradient preset.
"""
from __future__ import annotations

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

W, H = 1152, 432


def hexrgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255.0


GROUND = hexrgb("#0F1110")   # a shade deeper than the site's #151716
BONE = hexrgb("#E6E4DF")
TEAL = hexrgb("#2B9EA8")
RUST = hexrgb("#B5462A")
ASH = hexrgb("#8A8E8C")

FONT_CANDIDATES = [
    os.environ.get("BANNER_FONT", ""),
    os.path.expanduser("~/Library/Fonts/JetBrainsMono-Regular.ttf"),
    os.path.expanduser("~/Library/Fonts/JetBrainsMonoNerdFont-Regular.ttf"),
    "/Library/Fonts/JetBrainsMono-Regular.ttf",
    "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf",
    os.path.expanduser("~/.local/share/fonts/JetBrainsMono-Regular.ttf"),
]


def load_font(size):
    for p in FONT_CANDIDATES:
        if p and os.path.exists(p):
            return ImageFont.truetype(p, size)
    raise SystemExit("JetBrains Mono not found: install it, or set BANNER_FONT=/path/to/font.ttf")


# ---------------------------------------------------------------- glyphs
RAMP = " \u00b7:;=+*x%#&@"     # density ramp; re-sorted by measured ink coverage
STROKES = "-/|\\"             # 0, 45, 90, 135 degrees
STARS = "\u00b7+*"
NUMERALS = "0123456789.+-[],"   # the number tables


class Atlas:
    """Glyph bitmaps for one cell size, rendered supersampled then reduced."""

    def __init__(self, cw, ch, size, ss=4, extra=""):
        self.cw, self.ch = cw, ch
        font = load_font(int(size * ss))
        asc, desc = font.getmetrics()
        chars = list(dict.fromkeys(RAMP + STROKES + STARS + NUMERALS + extra))
        bm = {}
        for c in chars:
            img = Image.new("L", (cw * ss, ch * ss), 0)
            d = ImageDraw.Draw(img)
            w = d.textlength(c, font=font)
            d.text(((cw * ss - w) / 2, (ch * ss - (asc + desc)) / 2), c, fill=255, font=font)
            bm[c] = np.asarray(img.resize((cw, ch), Image.LANCZOS), np.float32) / 255
        cov = {c: b.mean() for c, b in bm.items()}
        self.ramp = sorted(RAMP, key=lambda c: cov[c])
        self.ramp_cov = np.array([cov[c] for c in self.ramp]) / cov[self.ramp[-1]]
        self.index = {c: i for i, c in enumerate(chars)}
        self.stack = np.stack([bm[c] for c in chars])
        self.lut = np.array([self.index[c] for c in self.ramp])
        self.strokes = np.array([self.index[c] for c in STROKES])
        self.space = self.index[" "]


def cell_mean(a, cw, ch):
    """Mean over each character cell: (H, W, ...) -> (rows, cols, ...)."""
    rows, cols = H // ch, W // cw
    v = a[: rows * ch, : cols * cw]
    return v.reshape(rows, ch, cols, cw, *a.shape[2:]).mean(axis=(1, 3))


def set_type(atlas, idx, color):
    """Typeset glyph indices (rows, cols) in colours (rows, cols, 3) -> (H, W, 3)."""
    g = atlas.stack[idx]
    img = g[..., None] * color[:, :, None, None, :]
    rows, cols = idx.shape
    img = img.transpose(0, 2, 1, 3, 4).reshape(rows * atlas.ch, cols * atlas.cw, 3)
    out = np.zeros((H, W, 3), np.float32)
    oy, ox = (H - rows * atlas.ch) // 2, (W - cols * atlas.cw) // 2
    out[oy:oy + img.shape[0], ox:ox + img.shape[1]] = img
    return out


# ---------------------------------------------------------------- finishing
def grain(seed=7, strength=0.03):
    """Static photographic grain (static so the GIF compresses and never flickers)."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((H, W)).astype(np.float32) * strength


def halation(img, radius=5.0, strength=0.12):
    """Film halation: highlights bleed a warm red halo back through the emulsion."""
    hi = np.clip(img.mean(-1) - 0.45, 0, None)
    halo = ndi.gaussian_filter(hi, radius)
    return img + halo[..., None] * np.array([1.0, 0.32, 0.18], np.float32) * strength * 4


def vignette(power=1.8, strength=0.62):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx, ny = (xx / W - 0.5) * 2, (yy / H - 0.5) * 2
    r = np.sqrt((nx * 0.85) ** 2 + ny ** 2)
    return 1 - strength * np.clip(r, 0, 1.4) ** power


def compose(ground, layers, grain_field=None):
    img = ground[None, None, :] * np.ones((H, W, 1), np.float32)
    for lay in layers:
        img = img + lay
    if grain_field is not None:
        img = img + grain_field[..., None] * (0.35 + img.mean(-1, keepdims=True))
    return np.clip(img, 0, 1)


def to_u8(img):
    x = np.clip(img, 0, None)
    x = x / (1 + 0.12 * x) * 1.12          # gentle filmic shoulder
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def rounded_mask(radius):
    """Opaque inside a rectangle with rounded corners, transparent outside. GIF
    transparency is on/off, so the test is per pixel centre (no antialiasing)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32) + 0.5
    cx = np.clip(xx, radius, W - radius)
    cy = np.clip(yy, radius, H - radius)
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2


def save(img, path, mask=None):
    rgb = to_u8(img)
    if mask is None:
        Image.fromarray(rgb).save(path)
    else:
        a = (mask * 255).astype(np.uint8)
        Image.fromarray(np.dstack([rgb, a]), "RGBA").save(path)
