"""
fetch_weights.py — take a small, real slice of GPT-2's weights for the banner.

GPT-2 small (openai-community/gpt2 on Hugging Face, MIT licence) ships as one
548 MB safetensors file. Safetensors is a JSON header followed by raw tensors,
so two HTTP range requests are enough: one for the header, one for the bytes we
want. Nothing else is downloaded.

The slice is the first rows of h.0.attn.c_attn.weight: the query/key/value
projection of the first attention layer, the first weights a token passes
through after its embedding. Saved to data/gpt2_h0_attn_c_attn.npy.

    python fetch_weights.py
"""
import json
import os
import struct
import urllib.request

import numpy as np

URL = "https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors"
TENSOR = "h.0.attn.c_attn.weight"
ROWS = 4
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "gpt2_h0_attn_c_attn.npy")


def get(a, b):
    req = urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b}", "User-Agent": "banner-render"})
    with urllib.request.urlopen(req) as r:
        return r.read()


def main():
    n = struct.unpack("<Q", get(0, 7))[0]
    header = json.loads(get(8, 8 + n - 1))
    t = header[TENSOR]
    assert t["dtype"] == "F32"
    rows, cols = t["shape"]
    start = 8 + n + t["data_offsets"][0]
    raw = get(start, start + ROWS * cols * 4 - 1)
    w = np.frombuffer(raw, "<f4").reshape(ROWS, cols)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.save(OUT, w)
    print(f"{TENSOR}[0:{ROWS}] {w.shape}  mean {w.mean():+.4f}  std {w.std():.4f}  -> {OUT}")


if __name__ == "__main__":
    main()
