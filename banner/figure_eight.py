"""
FIGURE EIGHT — an animated ASCII banner for github.com/kongesque

Three equal masses fly the figure-eight solution of the three-body problem.
They are never drawn. A river of light lies far behind them; their gravity
bends it on its way to us (thin-lens equation), and the result is set in type
on a rigid monospace grid: each character cell picks a glyph by ink density,
or a stroke (- / | \\) where the light has a strong directed edge. The bodies
show up only as what they do: arcs of glyphs bending round three silent voids.

    python figure_eight.py still 0 0.5     # stills at loop phases -> out/
    python figure_eight.py frames          # 80 frames -> frames/
    python figure_eight.py gif             # frames -> ../assets/figure-eight.gif

The loop is exact: after a third of a period the configuration repeats with
the bodies relabelled, so the last frame flows into the first. Deterministic:
same code, same pixels.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

import kit
from kit import W, H
import physics

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- parameters
P = dict(
    # scene
    ppu=190.0,            # output pixels per orbit unit
    cx=W * 0.62,          # where the barycentre sits on the canvas
    cy=H * 0.52,
    tilt=-7.0,            # degrees; the orbit plane is seen slightly rotated
    k=0.10,               # lens strength per body (theta_E^2)
    rc=0.06,              # core softening (orbit units)
    pupil=0.6,            # inside this fraction of theta_E the light is gone
    sx=4.6, sy=2.0,       # source plane half-extent (orbit units)
    src_ppu=380,          # source plane resolution (px per orbit unit)
    # type
    cell=(7, 13),         # character cell, pixels
    font_px=11.5,
    gain=1.08, gamma=1.0, # light -> ink density
    haze=0.8,             # broad glow around the river, set as sparse glyphs
    edge_coh=0.6,         # stroke glyphs need a coherent...
    edge_mag=0.45,        # ...and strong edge
    numerals=0.32,        # above this density a cell shows the number table
    min_token=5,          # shortest number (in characters) allowed on screen
    table="gpt2",         # which table: "gpt2" (LLM weights) or "ephemeris" (the orbit)
    dots=0.05,            # below this, haze thins into scattered single dots
    highlight=0.65,       # numerals brighter than this warm toward bone
    corner=16,            # rounded corners, px; transparent outside (GitHub strips CSS)
    grain=0.028,          # static film grain (0 = none; grain costs GIF bytes)
    # output
    frames=80,            # 8 s at 10 fps: glyphs change in steps anyway, and
    fps=10,               # half the frames keeps the GIF near 1 MB for a fast load
    seed=1729,
    signature="kongesque", sig_ink=1.0,   # set on the grid, bottom right
)


# ---------------------------------------------------------------- noise
def value_noise(shape, scale, rng):
    gh, gw = int(shape[0] / scale) + 4, int(shape[1] / scale) + 4
    g = rng.standard_normal((gh, gw)).astype(np.float32)
    z = ndi.zoom(g, scale, order=3, prefilter=False)
    return z[: shape[0], : shape[1]]


def fbm(shape, base, octaves, rng, gain=0.55):
    out = np.zeros(shape, np.float32)
    amp, sc, tot = 1.0, base, 0.0
    for _ in range(octaves):
        if sc < 1.5:
            break
        out += amp * value_noise(shape, sc, rng)
        tot += amp
        amp *= gain
        sc /= 2
    out /= tot
    return out / (out.std() + 1e-9)


# ---------------------------------------------------------------- the light
def source_light():
    """Emission in the source plane, in three narrowband channels.

    A long luminous river: striated along its length, split by a dark dust lane,
    OIII-teal in its core, a thin H-alpha seam on one shore, a haze around it."""
    ppu = P["src_ppu"]
    sh, sw = int(2 * P["sy"] * ppu), int(2 * P["sx"] * ppu)
    rng = np.random.default_rng(P["seed"] + 1)
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    u = xx / ppu - P["sx"]
    v = P["sy"] - yy / ppu

    big = fbm((sh, sw), 700 * ppu / 380, 3, rng)
    vc = 0.10 * np.sin(0.85 * u + 0.6) + 0.14 * u - 0.02 + 0.05 * big
    width = 0.27 * (0.75 + 0.25 * np.exp(-((u - 0.4) / 1.6) ** 2)) * (1 + 0.12 * big)
    d = (v - vc) / width                       # signed distance across the river

    # striations: anisotropic noise, ~9x longer along the river than across it
    tex_h, tex_w = 512, 4096
    stri = ndi.zoom(fbm((tex_h, tex_w // 9 + 1), 22, 5, rng), (1, 9), order=1)[:, :tex_w]
    ridge = np.clip(1 - np.abs(stri) * 0.85, 0, 1) ** 3.0
    a = (u + P["sx"]) / (2 * P["sx"]) * (tex_w - 1)
    b = np.clip((d + 3) / 6, 0, 1) * (tex_h - 1)
    fil = ndi.map_coordinates(ridge, [b, a], order=1, mode="nearest")
    fil2 = ndi.map_coordinates(stri, [b * 0.5 + 100, a * 0.7], order=1, mode="nearest")

    # long tail to the left, short fade before the right edge: energy stays in frame
    along = 0.05 + 0.95 * np.exp(-((u - 0.1) / np.where(u < 0.1, 3.4, 1.7)) ** 2)
    core = np.exp(-d ** 2 * 1.1) * along
    lane = 1 - 0.88 * np.exp(-((d - 0.22 + 0.10 * fil2) / 0.16) ** 2)

    cont = core * (0.16 + 0.84 * fil) * lane * 0.85
    o3 = np.exp(-d ** 2 * 2.6) * along * (0.10 + 0.90 * fil) * lane * 0.75
    seam = np.exp(-((d + 1.05 + 0.12 * fil2) / 0.13) ** 2) * along
    ha = seam * np.clip(0.4 + 0.6 * fil2, 0, None) * 0.85
    small = ndi.zoom(cont + o3 * 0.8, 1 / 8, order=1)
    haze = ndi.zoom(ndi.gaussian_filter(small, 10), 8, order=1)[:sh, :sw]
    haze = np.pad(haze, ((0, sh - haze.shape[0]), (0, sw - haze.shape[1])), mode="edge")
    haze = haze * 0.9 + 0.05 * np.exp(-d ** 2 * 0.07) * along

    # stars: points in the source plane, so the lens drags them into arcs too
    rng = np.random.default_rng(P["seed"] + 2)
    n = 300
    stars = np.zeros((sh, sw), np.float32)
    stars[rng.integers(6, sh - 6, n), rng.integers(6, sw - 6, n)] = \
        np.minimum(rng.pareto(1.2, n) * 0.25 + 0.05, 6)
    stars = ndi.gaussian_filter(stars, 0.9 * ppu / 190) * 14

    f32 = lambda x: x.astype(np.float32)
    return dict(c=f32(cont), o=f32(o3), h=f32(ha), z=f32(haze), stars=stars)


# ---------------------------------------------------------------- the lens
_GRID = None


def theta_grid():
    global _GRID
    if _GRID is None:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        _GRID = ((xx - P["cx"]) / P["ppu"], -(yy - P["cy"]) / P["ppu"])
    return _GRID


def deflect(tx, ty, masses):
    """beta = theta - sum_i k (theta - theta_i) / (|theta - theta_i|^2 + rc^2)"""
    bx, by = tx.copy(), ty.copy()
    dark = np.zeros_like(tx)
    soft = P["rc"] ** 2
    for (mx, my) in masses:
        dx, dy = tx - mx, ty - my
        r2 = dx * dx + dy * dy
        bx -= P["k"] * dx / (r2 + soft)
        by -= P["k"] * dy / (r2 + soft)
        # inside the Einstein ring the images are vanishingly faint: a void
        dark = np.maximum(dark, np.exp(-(r2 / (P["pupil"] ** 2 * P["k"])) ** 3))
    return bx, by, dark


def lens_map(masses):
    """Image-plane pixel -> source-plane pixel, plus how dark each pixel falls."""
    tx, ty = theta_grid()
    bx, by, dark = deflect(tx, ty, masses)
    ppu = P["src_ppu"]
    return (P["sy"] - by) * ppu, (bx + P["sx"]) * ppu, dark


def place(phase):
    m = physics.bodies(phase)
    a = np.radians(P["tilt"])
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return m @ R.T


# ---------------------------------------------------------------- the table
def ephemeris_rows(n=240):
    """The orbit's own ephemeris: t, then x, y of each body (G = m = 1 units).
    A third of a period is enough; after that the bodies have swapped places."""
    rows = []
    for i in range(n):
        ph = i / n
        t = ph * physics.T_PERIOD / 3
        rows.append(f"{t:6.4f}  " + "  ".join(f"{v:+.5f}" for v in physics.bodies(ph).ravel()))
    return rows


def weight_rows(per_line=8):
    """Real weights of a language model, printed the way PyTorch prints a tensor:
    the first rows of GPT-2's first attention projection (see fetch_weights.py)."""
    w = np.load(os.path.join(HERE, "data", "gpt2_h0_attn_c_attn.npy")).ravel()
    return ["[" + ", ".join(f"{x:7.4f}" for x in w[i:i + per_line]) + "],"
            for i in range(0, len(w) - per_line + 1, per_line)]


def ephemeris_page(cols=288, rows=64):
    """The table set on a character grid that lives in the source plane, behind
    the bodies. Blocks repeat across the page, each starting at a different row."""
    eph = weight_rows() if P["table"] == "gpt2" else ephemeris_rows()
    gutter = "   " if P["table"] == "gpt2" else "    "
    lines = []
    for r in range(rows):
        line, b = "", 0
        while len(line) < cols:
            line += eph[(r + b * 61) % len(eph)] + gutter
            b += 1
        lines.append(line[:cols])
    return np.array([list(l) for l in lines])


def whole_numbers(table, v, space, thr, min_len=2):
    """Which cells show the table. A number is shown whole or not at all:
    each run of table characters along a row is accepted only if its mean
    density clears the threshold and it doesn't run off the frame. Gaps
    between accepted numbers stay blank, so the table keeps its columns."""
    rows, cols = v.shape
    num = np.zeros(v.shape, bool)
    blank = np.zeros(v.shape, bool)
    for r in range(rows):
        ch_ = table[r] != space
        edges = np.flatnonzero(np.diff(np.r_[-1, ch_.astype(int), -1]))
        runs = list(zip(edges[:-1], edges[1:]))
        ok = []
        for a, b in runs:
            if ch_[a]:
                ok.append(a > 0 and b < cols and b - a >= min_len and v[r, a:b].mean() >= thr)
            else:
                ok.append(None)
        for i, (a, b) in enumerate(runs):
            if ok[i]:
                num[r, a:b] = True
            elif ok[i] is None:
                nb = [bool(ok[j]) for j in (i - 1, i + 1) if 0 <= j < len(runs)]
                # between two numbers: always blank; beside one: blank if bright
                blank[r, a:b] = all(nb) and len(nb) == 2 or (any(nb) and v[r, a:b].mean() >= thr)
    # and a one-cell margin, so no shading glyph ever touches a number
    blank |= (np.roll(num, 1, 1) | np.roll(num, -1, 1)) & ~num
    return num, blank


# ---------------------------------------------------------------- render
class Renderer:
    def __init__(self):
        self.src = source_light()
        cw, ch = P["cell"]
        self.atlas = kit.Atlas(cw, ch, P["font_px"], extra=P["signature"] or "")
        rows, cols = H // ch, W // cw
        # fixed per-cell dither: breaks banding between glyph levels, never flickers
        self.jit = (np.random.default_rng(3).random((rows, cols)) - 0.5) * 0.06
        self.rnd = np.random.default_rng(5).random((rows, cols))
        self.vig = kit.vignette(power=1.8, strength=0.62)
        self.mask = kit.rounded_mask(P["corner"]) if P["corner"] else None
        self.grain = kit.grain(seed=P["seed"], strength=P["grain"]) if P["grain"] else None
        # the table, as atlas indices, and the centre of every cell in orbit units
        page = ephemeris_page()
        self.page = np.vectorize(self.atlas.index.get)(page)
        self.oy, self.ox = (H - rows * ch) // 2, (W - cols * cw) // 2
        jj, ii = np.meshgrid(np.arange(cols), np.arange(rows))
        self.ctx = (self.ox + (jj + 0.5) * cw - P["cx"]) / P["ppu"]
        self.cty = -(self.oy + (ii + 0.5) * ch - P["cy"]) / P["ppu"]

    def numerals(self, masses):
        """Which character of the table the bent light reaches each cell from.
        Undeflected, cell (i, j) reads table cell (i, j); near a body the rows
        stretch, repeat and curve, but every glyph stays on the grid."""
        cw, ch = P["cell"]
        bx, by, _ = deflect(self.ctx, self.cty, masses)
        u = (bx * P["ppu"] + P["cx"] - self.ox) / cw
        v = (P["cy"] - by * P["ppu"] - self.oy) / ch
        R, C = self.page.shape
        return self.page[(np.floor(v).astype(int) + 14) % R, (np.floor(u).astype(int) + 40) % C]

    def frame(self, phase):
        cw, ch = P["cell"]
        A = self.atlas
        masses = place(phase)
        sy, sx, dark = lens_map(masses)
        s = {k: ndi.map_coordinates(v, [sy, sx], order=1, mode="constant", cval=0)
             for k, v in self.src.items()}
        light = (s["c"][..., None] * kit.BONE
                 + s["o"][..., None] * kit.TEAL * 1.15
                 + s["h"][..., None] * kit.RUST * 1.25)
        hz = kit.TEAL * 0.75 + kit.BONE * 0.25

        # ---- per cell: density, colour
        L = kit.cell_mean(light.mean(-1) + s["z"] * P["haze"], cw, ch)
        C = kit.cell_mean(light + s["z"][..., None] * hz * P["haze"], cw, ch)
        hue = C / (C.mean(-1, keepdims=True) + 1e-5)
        hue = hue / np.maximum(hue.max(-1, keepdims=True), 1)
        v = np.clip(L * P["gain"], 0, 1.4) ** P["gamma"] + self.jit
        v = v * (1 - kit.cell_mean(dark, cw, ch))
        # thin haze: below `dots` a cell is a single dot or nothing, with a
        # fixed per-cell threshold, so faint light scatters instead of tiling
        lo = v < P["dots"]
        v = np.where(lo, np.where(v > 0.025 + (P["dots"] - 0.02) * self.rnd, 1e-3, 0), v)
        idx = A.lut[np.searchsorted(A.ramp_cov, np.clip(v, 0, 1)).clip(0, len(A.ramp) - 1)]

        # ---- strokes where the light has a strong, coherent edge (structure tensor)
        e = light.mean(-1)
        gx, gy = ndi.sobel(e, 1), ndi.sobel(e, 0)
        jxx, jyy, jxy = (ndi.gaussian_filter(q, 2.5) for q in (gx * gx, gy * gy, gx * gy))
        S = kit.cell_mean(np.stack([jxx - jyy, 2 * jxy], -1), cw, ch)
        T = kit.cell_mean(jxx + jyy, cw, ch) + 1e-9
        coh = np.hypot(S[..., 0], S[..., 1]) / T
        stroke = (180 - (0.5 * np.degrees(np.arctan2(S[..., 1], S[..., 0])) + 90)) % 180
        use = (coh > P["edge_coh"]) & (np.sqrt(T) > P["edge_mag"]) & (v > 0.12) & (v < 0.55)
        idx = np.where(use, A.strokes[np.round(stroke / 45).astype(int) % 4], idx)

        num = np.zeros(v.shape, bool)
        if P["numerals"] is not None:
            table = self.numerals(masses)
            num, blank = whole_numbers(table, v, A.space, P["numerals"], P["min_token"])
            idx = np.where(num, table, np.where(blank, A.space, idx))

        ink = 0.24 + 0.95 * np.clip(v, 0, 1.3) ** 1.15
        ink = np.where(idx == A.space, 0, ink)
        col = hue * ink[..., None]
        # the brightest numerals warm toward bone: one focal highlight in the core
        w = (np.clip((v - P["highlight"]) / 0.5, 0, 1) * 0.7 * num)[..., None]
        col = col * (1 - w) + kit.BONE * ink[..., None] * w

        # ---- stars: single glyphs in bone
        st = kit.cell_mean(np.clip(s["stars"], 0, 3), cw, ch) * cw * ch / 6
        star = np.where(st > 1.2, A.index["*"], np.where(st > 0.45, A.index["+"], A.index["\u00b7"]))
        is_star = (st > 0.12) & (v < 0.25) & ~num & (st == ndi.maximum_filter(st, 3))
        idx = np.where(is_star, star, idx)
        col = np.where(is_star[..., None], kit.BONE * np.clip(0.35 + st * 0.5, 0, 1.1)[..., None], col)

        # ---- signature, on the grid like everything else
        if P["signature"]:
            rows, cols = v.shape
            r, c0 = rows - 2, cols - 3 - len(P["signature"])
            for j, c in enumerate(P["signature"]):
                idx[r, c0 + j] = A.index[c]
                col[r, c0 + j] = kit.ASH * P["sig_ink"]

        # ---- set the type, then analog finishing
        img = kit.compose(kit.GROUND, [kit.set_type(A, idx, col.astype(np.float32))])
        img = kit.halation(img, radius=5, strength=0.12)
        img = img * self.vig[..., None] + kit.GROUND * (1 - self.vig[..., None]) * 0.6
        return kit.compose(np.zeros(3, np.float32), [img], self.grain)


# ---------------------------------------------------------------- cli
_R = None


def _init_worker():
    global _R
    _R = Renderer()


def _render_one(args):
    i, n, d = args
    kit.save(_R.frame(i / n), os.path.join(d, f"f{i:04d}.png"), _R.mask)
    return i


def render_frames():
    d = os.path.join(HERE, "frames")
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):
        if f.endswith(".png"):
            os.remove(os.path.join(d, f))
    n = P["frames"]
    from multiprocessing import Pool
    with Pool(min(8, os.cpu_count() or 2), initializer=_init_worker) as pool:
        for _ in pool.imap_unordered(_render_one, [(i, n, d) for i in range(n)]):
            pass
    print(f"{n} frames -> {d}")
    return d


def encode_gif(frames_dir, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    frames = sorted(os.path.join(frames_dir, f) for f in os.listdir(frames_dir) if f.endswith(".png"))
    if shutil.which("gifski"):
        subprocess.run(["gifski", "--fps", str(P["fps"]), "--quality", "70",
                        "--motion-quality", "50", "--lossy-quality", "50",
                        "-o", out, *frames], check=True)
    else:
        print("gifski not found; falling back to ffmpeg (larger file)")
        pal = os.path.join(frames_dir, "palette.png")
        src = os.path.join(frames_dir, "f%04d.png")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(P["fps"]), "-i", src,
                        "-vf", "palettegen=max_colors=96:stats_mode=full", pal], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(P["fps"]), "-i", src,
                        "-i", pal, "-lavfi", "paletteuse=dither=none:diff_mode=rectangle",
                        "-loop", "0", out], check=True)
    print(f"{out}  {os.path.getsize(out) / 1e6:.2f} MB")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "still"
    if cmd == "still":
        r = Renderer()
        os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
        for ph in [float(x) for x in sys.argv[2:]] or [0.0]:
            kit.save(r.frame(ph), os.path.join(HERE, "out", f"still_{ph:.3f}.png"), r.mask)
    elif cmd == "frames":
        render_frames()
    elif cmd == "gif":
        encode_gif(render_frames(), os.path.join(HERE, "..", "assets", "figure-eight.gif"))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
