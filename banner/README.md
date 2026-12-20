# figure eight

Three equal masses fly the figure-eight solution of the three-body problem
(Moore 1993; Chenciner & Montgomery 2000). It's a rare periodic orbit in a problem
that has no general solution. The bodies are never drawn.

A river of light lies far behind them. On its way to us it bends around each body
(the thin-lens equation), and the result is set in type on a fixed monospace grid,
164 × 33 cells of JetBrains Mono. Each cell picks one character by how much light
falls in it (` · : ; = + * x # & % @`, sorted by measured ink), or a stroke
(`- / | \`) where the light has a strong, coherent edge (a structure tensor per cell).
Nothing is scaled or warped: the characters stay put and only change. The bodies
show up as what they do, arcs of glyphs bending around three moving voids.

Through the brightest strands runs a tensor: real weights of a language model,
the first rows of GPT-2 small's first attention projection (`h.0.attn.c_attn.weight`),
printed the way PyTorch prints them, `[-0.4738, -0.2614, -0.0978, …],`. The tensor
lies in the source plane behind the bodies, on a character grid of its own, and each
cell shows the character its bent ray of light comes from. Far from the bodies the
values read as written. Near one, they stretch into runs and curve around it,
still one character per cell.

## Decisions

- **ASCII, not an image.** Every frame is real text on a rigid grid. Gravity changes
  which glyph sits in a cell, never the size or position of the glyph.
- **ASCII carries the shape, the weights carry the data.** Only cells brighter than
  0.32 can show the tensor; everything else is density glyphs and strokes.
- **Whole, readable numbers.** A value is shown whole or not at all: each run of
  tensor characters along a row needs a mean density above the threshold, at least
  five characters, and to sit fully inside the frame. Every value keeps a one-cell
  blank margin, so shading never chews into it.
- **One highlight.** The brightest values warm from teal toward bone.
- **Colour.** Ground and ink come from kongesque.com. The teal accent sits on the
  OIII emission line, and rust stands in for H-alpha: the narrowband palette astronomers
  use. Teal holds the river's core, rust is a single seam on one shore, and bone
  white is kept for stars and the densest characters.
- **Strokes.** Edges are measured on the light only, not the haze, and only above
  the 90th percentile of edge strength. Otherwise the whole field fills with dashes.
- **Texture.** A fixed per-cell dither stops banding between glyph levels without
  flickering. Then come red film halation, a vignette, and static grain.
- **Everything on the grid.** Stars are one glyph at their brightest cell, and the
  `kongesque` signature is set in grid cells like the rest.
- **Composition.** The barycentre sits right of centre. The river has a long tail to
  the left, fades before the right edge, and leaves dark negative space above and below.
- **Loop.** After a third of a period the configuration repeats with the bodies
  relabelled, so the last frame flows into the first exactly: 80 frames, 8 s.
- **Weight.** 10 fps, not 20: glyphs change in discrete steps, so the extra frames
  added bytes, not smoothness. The GIF is about 1 MB, so it loads fast on GitHub.
- **Rounded corners.** GitHub strips CSS from READMEs, so the corners (16 px) are
  baked into the GIF as transparent pixels and show the page behind in both light
  and dark mode. GIF transparency is on or off, so the curve has no antialiasing.

## The weights

`data/gpt2_h0_attn_c_attn.npy` holds the first 4 rows (4 × 2304 float32, 37 KB) of
GPT-2 small (`openai-community/gpt2` on Hugging Face, MIT licence).
`python fetch_weights.py` fetches them again with two byte-range requests to the
safetensors file, one for the header and one for the rows, so the 548 MB model is
never downloaded.

`P["table"] = "ephemeris"` swaps the tensor for the orbit's own ephemeris (t and the
x, y of each body), which the bodies then bend.

## Render

```bash
pip install -r requirements.txt
```

```bash
python figure_eight.py gif
```

This writes `frames/` and then `../assets/figure-eight.gif` (1152 × 432, 10 fps, about 1 MB).
It needs JetBrains Mono (set `BANNER_FONT=/path/to/font.ttf` if it isn't found) and
[gifski](https://gif.ski) for the small file size; without gifski it falls back to
ffmpeg and the file is larger. `python figure_eight.py still 0 0.5` renders single frames.
Output is deterministic.

All the tunable parameters live in `P` at the top of `figure_eight.py`.

## Interactive

`web/index.html` is the same system in WebGL2: the light is computed per sample,
each character cell picks its glyph (or looks up the tensor through the lens) in a
shader, and a glyph atlas drawn at your screen's exact cell size sets the type.
Open it directly in a browser. Your pointer becomes a fourth body; hold it down to
make it heavy; space pauses.
