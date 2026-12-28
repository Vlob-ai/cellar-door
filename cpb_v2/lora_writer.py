"""Strict GGUF v3 subset for Generation 2. No llama or ggml imports."""
from __future__ import annotations

import hashlib
import io
import re
import struct
from uuid import uuid4

import numpy as np

from pathlib import Path
from . import contract as c

ARCH = ("Mu" + "se-Glim" + "mer").lower()
ALIGN = 32
HEADER = {"general.architecture": ARCH, "general.type": "adapter", "adapter.type": "lora"}


def _scope(name, allow_output_weight, rank):
    if allow_output_weight and name == "output.weight":
        return
    match = re.fullmatch(r"blk\.([0-9]{2})\.(\w+)\.weight", name)
    if (not match or int(match[1]) not in c.ALLOWED_LAYERS
            or match[2] not in {mat for _, mat, _ in c.EDIT_MATRICES}):
        raise ValueError(f"Out of Generation 2 scope: {name}")
    band = "mid_rank" if int(match[1]) in c.MID_EDIT_LAYERS else "late_rank"
    if any(dose[band] != rank for dose in c.CANDIDATE_GRID.values()):
        raise ValueError(f"Unexpected {band} for {name}: {rank}")


def _alpha(value):
    value = float(np.float32(value))
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Expected positive finite float32 alpha")
    return value


def encode_factors(a, b, alpha=1.0, compensate=True):
    """Single encoding path shared by the shield audit and serializer."""
    a, b = (np.array(x, dtype=np.float32, copy=True) for x in (a, b))
    if a.ndim != 2 or b.ndim != 2 or min(*a.shape, *b.shape) < 1 or a.shape[0] != b.shape[1]:
        raise ValueError((a.shape, b.shape))
    with np.errstate(over="raise", invalid="raise"):
        if compensate:
            b *= a.shape[0] / _alpha(alpha)
        for row, col in zip(a, b.T):
            na, nb = float(np.linalg.norm(row)), float(np.linalg.norm(col))
            if na and nb:
                target = np.sqrt(na * nb)
                row *= target / na
                col *= target / nb
        ah, bh = (np.ascontiguousarray(x, dtype="<f2") for x in (a, b))
    for x, h in ((a, ah), (b.T, bh.T)):
        if not np.isfinite(h).all() or np.any(x.any(1) & ~h.any(1)):
            raise ValueError("F16 factor overflow or underflow")
    return ah, bh


def encoded_sha256(a, b):
    return hashlib.sha256(a.tobytes() + b.tobytes()).hexdigest()


def _string(s):
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _tensor(name, a, b, norm):
    return dict(base_tensor=name, rank=len(a), d_in=a.shape[1], d_out=len(b),
                delta_frobenius=float(norm), encoded_sha256=encoded_sha256(a, b))


def _manifest(path, raw, tensors):
    return dict(path=str(path), size_bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                n_edited_matrices=len(tensors), tensors=tensors)


def write_v2_lora_gguf(out_path, lora_pairs, alpha=1.0, arch=ARCH,
                         metadata_extra=None, compensate_alpha_over_rank=True, allow_output_weight=False) -> dict:
    path = Path(out_path).resolve()
    if Path(__file__).resolve().parents[1] in path.parents:
        raise ValueError("Choose an output outside the source tree")
    if not lora_pairs or arch != HEADER["general.architecture"]:
        raise ValueError("Expected nonempty LoRA")
    alpha = _alpha(alpha)
    kv = {**HEADER, "adapter.lora.alpha": alpha}
    for key, value in sorted((metadata_extra or {}).items()):
        if key in kv or key == "general.alignment":
            raise ValueError(f"Reserved metadata: {key}")
        kv[key] = str(value)
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 2 * len(lora_pairs), len(kv)))
    for key, value in kv.items():
        header += _string(key)
        header += struct.pack("<I", 8) + _string(value) if isinstance(value, str) else struct.pack("<If", 6, value)
    data = bytearray()
    tensors = []
    for name, pair in sorted(lora_pairs.items()):
        a, b = encode_factors(*pair, alpha, compensate_alpha_over_rank)
        _scope(name, allow_output_weight, len(a))
        for suffix, arr in ((".lora_a", a), (".lora_b", b)):
            header += _string(name + suffix) + struct.pack("<IQQIQ", 2, *arr.shape[::-1], 1, len(data))
            data += arr.tobytes()
            data += bytes(-len(data) % ALIGN)
        x, y = a.astype(float), b.astype(float) * (alpha / len(a))
        norm = np.sqrt(max(0., np.sum((x @ x.T) * (y.T @ y))))
        tensors.append(_tensor(name, a, b, norm))
    raw = header + bytes(-len(header) % ALIGN) + data
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(path.with_suffix(f".{uuid4().hex}.tmp"))
    try:
        with tmp.open("xb") as f:
            f.write(raw)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return _manifest(path, raw, tensors)


def read_and_verify_v2_lora_gguf(gguf_path, expected_geometry=None, allow_output_weight=False) -> dict:
    """Parse the writer's canonical layout and reconstruct each delta by its Gram matrices."""
    path = Path(gguf_path)
    raw = Path(path.resolve()).read_bytes()
    f = io.BytesIO(raw)

    def take(n):
        if n > len(raw) - f.tell():
            raise ValueError("Truncated GGUF")
        return f.read(n)

    def unpack(fmt):
        return struct.unpack(fmt, take(struct.calcsize(fmt)))

    def string():
        return take(unpack("<Q")[0]).decode("utf8")

    def align():
        if any(take(-f.tell() % ALIGN)):
            raise ValueError("Nonzero alignment padding")

    magic, version, count, nk = unpack("<4sIQQ")
    if magic != b"GGUF" or version != 3 or not count or count % 2:
        raise ValueError("Invalid GGUF v3 LoRA header")
    kv = {}
    for _ in range(nk):
        key, kind = string(), unpack("<I")[0]
        if key in kv or key == "general.alignment" or kind != (6 if key == "adapter.lora.alpha" else 8):
            raise ValueError(key)
        kv[key] = string() if kind == 8 else unpack("<f")[0]
    if any(kv.get(k) != v for k, v in HEADER.items()):
        raise ValueError("Invalid adapter metadata")
    alpha = _alpha(kv.get("adapter.lora.alpha", 0))
    shapes = {}
    offset = 0
    for _ in range(count):
        name = string()
        base, _, suffix = name.rpartition(".")
        nd, x, y, kind, off = unpack("<IQQIQ")
        if (suffix not in ("lora_a", "lora_b") or name in shapes or nd != 2
                or min(x, y) < 1 or kind != 1 or off != offset):
            raise ValueError(f"Invalid descriptor: {name}")
        _scope(base, allow_output_weight, y if suffix == "lora_a" else x)
        shapes[name] = (y, x)
        offset += 2 * x * y
        offset += -offset % ALIGN
    align()
    if f.tell() + offset != len(raw):
        raise ValueError("Incorrect GGUF payload size")
    arrays = {}
    for name, (y, x) in shapes.items():
        arr = np.frombuffer(take(2*x*y), dtype="<f2").reshape(y, x)
        if not np.isfinite(arr).all():
            raise ValueError(f"Nonfinite values: {name}")
        arrays[name] = arr
        align()
    bases = sorted({name.rsplit(".", 1)[0] for name in arrays})
    if len(bases)*2 != count or (expected_geometry is not None and set(expected_geometry) != set(bases)):
        raise ValueError("Incomplete factor inventory")
    tensors = []
    for name in bases:
        a, b = arrays[name + ".lora_a"], arrays[name + ".lora_b"]
        if len(a) != b.shape[1]:
            raise ValueError(f"Rank mismatch: {name}")
        info = _tensor(name, a, b, 0)
        if expected_geometry is not None:
            expected = expected_geometry[name]
            if "encoded_sha256" not in expected or any(
                k in expected and info[k] != expected[k] for k in ("rank", "d_in", "d_out", "encoded_sha256")
            ):
                raise ValueError(f"Serialized geometry mismatch: {name}")
        # Trace of the two rank-sized Gram matrices avoids materializing the delta.
        x, y = a.astype(float), b.astype(float) * (alpha / len(a))
        sq = np.sum((x @ x.T) * (y.T @ y))
        info["delta_frobenius"] = float(np.sqrt(sq))
        tensors.append(info)
    return dict(_manifest(path, raw, tensors), metadata=kv, verified=True)
