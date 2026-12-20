# figure eight

Three equal masses fly the figure-eight solution of the three-body problem
(Moore 1993; Chenciner & Montgomery 2000). They are never drawn. A river of light
behind them bends around each body (thin-lens equation), and the result is set in
type on a fixed 164 × 33 grid: each cell picks a character by how much light falls
in it, or a stroke (`- / | \`) where the light has a strong edge.

The numbers are real weights: the first rows of GPT-2 small's first attention
projection (`h.0.attn.c_attn.weight`, MIT licence), printed the way PyTorch prints
them. They lie behind the bodies too, so near one they stretch and curve around it.

After a third of a period the bodies have swapped places, so the 80-frame loop is exact.

## Render

```bash
pip install -r requirements.txt
```

```bash
python figure_eight.py gif
```

Writes `../assets/figure-eight.gif` (1152 × 432, 10 fps, about 1 MB). Needs
JetBrains Mono (or `BANNER_FONT=/path/to/font.ttf`) and [gifski](https://gif.ski).
`python figure_eight.py still 0 0.5` renders single frames. Every parameter is in
`P` at the top of `figure_eight.py`; output is deterministic.
