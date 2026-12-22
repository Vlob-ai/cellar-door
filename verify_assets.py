"""Offline staging checks only. Never import g2p_en's NLTK downloader."""
import ast
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from settings import ASSETS as root
packages = root / "packages"
g2p = packages / "g2p_en"


def predict(word):
    # Single-word GRU inference with g2p_en 2.1.0's original label order.
    tree = ast.parse((g2p / "g2p.py").read_text(encoding="utf8"))
    labels = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                  and ast.unparse(n.targets[0]) == "self.phonemes")
    phones = ast.literal_eval(labels.left) + ast.literal_eval(labels.right)
    with np.load(g2p / "checkpoint20.npz", allow_pickle=False) as archive:
        weights = dict(archive)

    def step(prefix, index, state):
        x = weights[prefix + "_emb"][index]
        def affine(v, suffix):
            return np.split(weights[prefix + "_w_" + suffix] @ v
                            + weights[prefix + "_b_" + suffix], 3)
        r, z, n = affine(x, "ih")
        rh, zh, nh = affine(state, "hh")
        reset = 1 / (1 + np.exp(-r - rh))
        keep = 1 / (1 + np.exp(-z - zh))
        return keep * state + (1 - keep) * np.tanh(n + reset * nh)

    state = np.zeros(weights["enc_w_hh"].shape[1], np.float32)
    for idx in [ord(c) - ord("a") + 3 for c in word] + [2]:
        state = step("enc", idx, state)
    idx = 2
    result = []
    for _ in range(20):
        state = step("dec", idx, state)
        idx = (weights["fc_w"] @ state + weights["fc_b"]).argmax()
        if idx == 3:
            break
        result.append(phones[idx])
    return result


if __name__ == "__main__":
    files = json.loads(Path(__file__).with_name("assets.json").read_text())
    bad = [f for f, digest in files.items() if not (root/f).is_file() or hashlib.sha256((root/f).read_bytes()).hexdigest() != digest]
    if bad:
        raise SystemExit("Missing or mismatched assets: " + ", ".join(bad))
    print(len(files), "asset hashes verified")
