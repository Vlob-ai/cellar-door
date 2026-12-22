"""Direct b13526 llama.dll GPU prefill logit & KL-divergence engine for CPB-v1.

Backend for llama.cpp b13526 (CUDA 13.5):
- Evaluates exact float32 [N, vocabulary size] logits across entire prompts/passages in one GPU forward pass.
- Powers Task B1 deterministic phonaesthetic minimal pairs, Task A3/B3/C1 contrastive entailment margins,
  Guardrail D1a exact clean-prose Perplexity & full-vocabulary next-token KL(P_C0 || P_cand),
  and Guardrail D1b function-word vs. content-word generation cross-perplexity under C0.
"""
from __future__ import annotations

import ctypes as C
import math
import os

# Prevent OpenMP runtime clash when PyTorch (libiomp5md.dll, CPU MiniLM) and b13526 (libomp.dll, LLVM CUDA) coexist in one Python process
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import re
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from cpb_lexicon import CLOSED_CLASS_CLITICS
from llama_client import checked_scale, model_digest
from llama_client import PROJECT_ROOT, ROOT, ResponseCache, query_gpu_state, verify_model_identity

from settings import MIN_FREE_MIB, BIN as B13526_DIR


class _Batch(C.Structure):
    _fields_ = [
        ("n_tokens", C.c_int32),
        ("token", C.POINTER(C.c_int32)),
        ("embd", C.c_void_p),
        ("pos", C.POINTER(C.c_int32)),
        ("n_seq_id", C.POINTER(C.c_int32)),
        ("seq_id", C.POINTER(C.POINTER(C.c_int32))),
        ("logits", C.POINTER(C.c_int8)),
    ]


LOG_CB = C.CFUNCTYPE(None, C.c_int, C.c_char_p, C.c_void_p)


def _discover_struct_sizes(llama_dll: C.CDLL) -> Tuple[type, type, int]:
    """Probe exact return struct sizes and n_gpu_layers offset of b13526 default params safely."""
    # Allocate generous 256-byte return buffers filled with sentinel 0xAA to measure exact written struct size
    class Probe256(C.Structure):
        _fields_ = [("raw", C.c_ubyte * 256)]

    # Test candidate sizes for ModelParams (in llama.cpp b11146..b13526 typically 0x48..0x78 bytes, 8-byte aligned)
    # In Win64 x64 ABI, structs > 8 bytes returned by value pass a hidden pointer in RCX and write sizeof(struct) bytes!
    probe_mp = Probe256((C.c_ubyte * 256)(*([0xAA] * 256)))
    fn_mp = llama_dll.llama_model_default_params
    fn_mp.argtypes = [C.POINTER(Probe256)]
    fn_mp.restype = None
    fn_mp(C.byref(probe_mp))
    mp_bytes = bytes(probe_mp.raw)
    mp_size = 256
    while mp_size > 0 and mp_bytes[mp_size - 1] == 0xAA:
        mp_size -= 1
    mp_size = ((mp_size + 7) // 8) * 8

    probe_cp = Probe256((C.c_ubyte * 256)(*([0xAA] * 256)))
    fn_cp = llama_dll.llama_context_default_params
    fn_cp.argtypes = [C.POINTER(Probe256)]
    fn_cp.restype = None
    fn_cp(C.byref(probe_cp))
    cp_bytes = bytes(probe_cp.raw)
    cp_size = 256
    while cp_size > 0 and cp_bytes[cp_size - 1] == 0xAA:
        cp_size -= 1
    cp_size = ((cp_size + 7) // 8) * 8

    # Verify ContextParams leading 4 uint32 fields: n_ctx=512, n_batch=2048, n_ubatch=512, n_seq_max=1
    c0, c1, c2, c3 = struct.unpack_from("<IIII", cp_bytes, 0)
    if (c0, c1, c2, c3) != (512, 2048, 512, 1):
        raise RuntimeError(f"Unexpected b13526 ContextParams header: {(c0, c1, c2, c3)}")

    # Locate n_gpu_layers in ModelParams (default is -1 in GPU builds, followed by split_mode = 1)
    ngl_offset = None
    for off in (0x10, 0x14, 0x18, 0x08, 0x0C, 0x1C, 0x20):
        if off + 8 <= mp_size:
            v_ngl, v_sm = struct.unpack_from("<ii", mp_bytes, off)
            if v_ngl in (-1, 99, 999) and v_sm in (0, 1, 2):
                ngl_offset = off
                break
    if ngl_offset is None:
        raise RuntimeError(f"Could not locate n_gpu_layers in b13526 ModelParams (size={mp_size:#x})")

    class ModelParams(C.Structure):
        _fields_ = [("raw", C.c_ubyte * mp_size)]

    class ContextParams(C.Structure):
        _fields_ = [("raw", C.c_ubyte * cp_size)]

    return ModelParams, ContextParams, ngl_offset


_LIB_CACHE = None


def _get_b13526_lib():
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    os.add_dll_directory(str(B13526_DIR))
    os.environ["PATH"] = str(B13526_DIR) + os.pathsep + os.environ.get("PATH", "")
    for dep in ("cudart64_13.dll", "cublasLt64_13.dll", "cublas64_13.dll", "libomp.dll"):
        p = B13526_DIR / dep
        if p.is_file():
            C.CDLL(str(p))
    base = C.CDLL(str(B13526_DIR / "ggml-base.dll"))
    ggml = C.CDLL(str(B13526_DIR / "ggml.dll"))
    llama = C.CDLL(str(B13526_DIR / "llama.dll"))

    ModelParams, ContextParams, ngl_off = _discover_struct_sizes(llama)
    vp, i32, sz = C.c_void_p, C.c_int32, C.c_size_t
    ggml.ggml_backend_load_all_from_path.argtypes = [C.c_char_p]
    ggml.ggml_backend_load_all_from_path.restype = None

    protos = {
        "llama_backend_init": ([], None),
        "llama_log_set": ([LOG_CB, vp], None),
        "llama_model_default_params": ([], ModelParams),
        "llama_context_default_params": ([], ContextParams),
        "llama_model_load_from_file": ([C.c_char_p, ModelParams], vp),
        "llama_model_free": ([vp], None),
        "llama_init_from_model": ([vp, ContextParams], vp),
        "llama_free": ([vp], None),
        "llama_model_get_vocab": ([vp], vp),
        "llama_vocab_n_tokens": ([vp], i32),
        "llama_vocab_bos": ([vp], i32),
        "llama_tokenize": ([vp, C.c_char_p, i32, C.POINTER(i32), i32, C.c_bool, C.c_bool], i32),
        "llama_token_to_piece": ([vp, i32, C.c_char_p, i32, i32, C.c_bool], i32),
        "llama_decode": ([vp, _Batch], i32),
        "llama_get_memory": ([vp], vp),
        "llama_memory_clear": ([vp, C.c_bool], None),
        "llama_get_logits": ([vp], C.POINTER(C.c_float)),
        "llama_synchronize": ([vp], None),
        "llama_adapter_lora_init": ([vp, C.c_char_p], vp),
        "llama_adapter_lora_free": ([vp], None),
        "llama_set_adapters_lora": ([vp, C.POINTER(vp), sz, C.POINTER(C.c_float)], i32),
    }
    for name, (args, res) in protos.items():
        fn = getattr(llama, name)
        fn.argtypes = args
        fn.restype = res

    logs: List[str] = []

    def _on_log(level, text, _):
        if level <= 2 and text:
            logs.append(text.decode("utf-8", "replace").strip())

    cb = LOG_CB(_on_log)
    llama.llama_log_set(cb, None)
    ggml.ggml_backend_load_all_from_path(str(B13526_DIR).encode("utf-8"))
    llama.llama_backend_init()

    _LIB_CACHE = (llama, base, ggml, ModelParams, ContextParams, ngl_off, cb, logs)
    return _LIB_CACHE


def _put_bytes(struct_obj, offset: int, fmt: str, value: Any) -> None:
    raw = bytearray(bytes(struct_obj.raw))
    struct.pack_into(fmt, raw, offset, value)
    C.memmove(C.addressof(struct_obj), bytes(raw), len(raw))


class B13526LogitEngine:
    """Context-managed GPU logit/logprob/KL evaluator for a GGUF model."""

    def __init__(
        self,
        model_path: Path,
        n_ctx: int = 2048,
        n_batch: int = 1024,
        use_cache: bool = True,
        lora_path: Optional[Path] = None,
        lora_scale: float = 1.0,
    ) -> None:
        self.model_path = Path(model_path)
        self.base_model_sha256 = verify_model_identity(self.model_path)
        self.lora_path = Path(lora_path) if lora_path is not None else None
        self.lora_scale = checked_scale(lora_scale)
        self.lora_sha256 = verify_model_identity(self.lora_path) if self.lora_path is not None else None
        self.lora_adapter = None
        self.n_ctx = n_ctx
        self.n_batch = n_batch
        model_digest(self.base_model_sha256, self.lora_sha256, self.lora_scale)
        self.cache = ResponseCache() if use_cache else None
        self.model = None
        self.ctx = None
        self.mem = None
        self.vocab = None
        self.n_vocab = 0
        self.bos_id = 0

    @property
    def model_sha256(self) -> str:
        return model_digest(self.base_model_sha256, self.lora_sha256, self.lora_scale)

    @property
    def model_id(self) -> str:
        return self.model_sha256

    def list_adapters(self) -> List[str]:
        return [self.lora_sha256] if self.lora_sha256 else []

    def __enter__(self) -> "B13526LogitEngine":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def open(self) -> None:
        free_mib, total_mib, util_pct = query_gpu_state()
        if util_pct >= 85 or free_mib < MIN_FREE_MIB:
            raise RuntimeError(f"GPU busy before B13526LogitEngine (free={free_mib} MiB, util={util_pct}%)")

        llama, _, _, _, _, ngl_off, _, _ = _get_b13526_lib()
        mp = llama.llama_model_default_params()
        _put_bytes(mp, ngl_off, "<i", 999)
        self.model = llama.llama_model_load_from_file(str(self.model_path).encode("utf-8"), mp)
        if not self.model:
            raise RuntimeError(f"Failed to load GGUF via b13526 llama.dll: {self.model_path}")

        self.vocab = llama.llama_model_get_vocab(self.model)
        self.n_vocab = int(llama.llama_vocab_n_tokens(self.vocab))
        self.bos_id = int(llama.llama_vocab_bos(self.vocab))

        cp = llama.llama_context_default_params()
        _put_bytes(cp, 0, "<I", self.n_ctx)
        _put_bytes(cp, 4, "<I", self.n_batch)
        _put_bytes(cp, 8, "<I", self.n_batch)
        self.ctx = llama.llama_init_from_model(self.model, cp)
        if not self.ctx:
            llama.llama_model_free(self.model)
            self.model = None
            raise RuntimeError("Failed to create b13526 llama_context")
        self.mem = llama.llama_get_memory(self.ctx)
        if self.lora_path is not None:
            try:
                self.lora_adapter = llama.llama_adapter_lora_init(self.model, str(self.lora_path).encode())
                if not self.lora_adapter:
                    raise RuntimeError("Failed to load LoRA adapter")
                self.set_lora_scale(self.lora_scale)
            except Exception:
                self.close()
                raise

    def set_lora_scale(self, scale: float) -> None:
        scale = checked_scale(scale)
        if not self.ctx or not self.lora_adapter:
            raise RuntimeError("LoRA adapter is not loaded")
        llama = _get_b13526_lib()[0]
        adapters = (C.c_void_p * 1)(self.lora_adapter) if scale else None
        scales = (C.c_float * 1)(scale) if scale else None
        if llama.llama_set_adapters_lora(self.ctx, adapters, int(bool(scale)), scales):
            raise RuntimeError("LoRA activation failed")
        self.lora_scale = scale

    def close(self) -> None:
        llama = _get_b13526_lib()[0]
        if self.ctx is not None:
            if self.lora_adapter is not None:
                llama.llama_set_adapters_lora(self.ctx, None, 0, None)
            llama.llama_free(self.ctx)
            self.ctx = None
        if self.lora_adapter is not None:
            llama.llama_adapter_lora_free(self.lora_adapter)
            self.lora_adapter = None
        if self.model is not None:
            llama.llama_model_free(self.model)
            self.model = None
        time.sleep(1.2)

    def tokenize(self, text: str, add_special: bool = True, parse_special: bool = False) -> List[int]:
        llama = _get_b13526_lib()[0]
        data = text.encode("utf-8")
        cap = len(data) + 16
        buf = (C.c_int32 * cap)()
        n = llama.llama_tokenize(self.vocab, data, len(data), buf, cap, add_special, parse_special)
        if n < 0:
            cap = -n
            buf = (C.c_int32 * cap)()
            n = llama.llama_tokenize(self.vocab, data, len(data), buf, cap, add_special, parse_special)
        return list(buf[:n])

    def piece(self, tok_id: int) -> str:
        llama = _get_b13526_lib()[0]
        buf = C.create_string_buffer(256)
        n = llama.llama_token_to_piece(self.vocab, tok_id, buf, len(buf), 0, False)
        return buf.raw[: max(n, 0)].decode("utf-8", "replace")

    def forward_logits(self, token_ids: Sequence[int]) -> np.ndarray:
        """Return float32 array [len(token_ids), n_vocab] of exact logits for every position."""
        if len(token_ids) > self.n_batch:
            token_ids = token_ids[: self.n_batch]
        llama = _get_b13526_lib()[0]
        llama.llama_memory_clear(self.mem, True)
        n = len(token_ids)
        tok = (C.c_int32 * n)(*token_ids)
        pos = (C.c_int32 * n)(*range(n))
        nseq = (C.c_int32 * n)(*([1] * n))
        zero = (C.c_int32 * 1)(0)
        seq = (C.POINTER(C.c_int32) * n)(*([C.cast(zero, C.POINTER(C.c_int32))] * n))
        logits_mask = (C.c_int8 * n)(*([1] * n))
        batch = _Batch(
            n,
            C.cast(tok, C.POINTER(C.c_int32)),
            None,
            C.cast(pos, C.POINTER(C.c_int32)),
            C.cast(nseq, C.POINTER(C.c_int32)),
            C.cast(seq, C.POINTER(C.POINTER(C.c_int32))),
            C.cast(logits_mask, C.POINTER(C.c_int8)),
        )
        rc = llama.llama_decode(self.ctx, batch)
        if rc != 0:
            raise RuntimeError(f"llama_decode failed with rc={rc} on {n} tokens")
        llama.llama_synchronize(self.ctx)
        ptr = llama.llama_get_logits(self.ctx)
        return np.ctypeslib.as_array(ptr, shape=(n, self.n_vocab)).copy()

    def score_text_logprobs(self, text: str) -> Dict[str, Any]:
        """Compute exact per-token log-probabilities, overall PPL, function-word PPL, and content-word PPL."""
        cache_key = {"text": text}
        if self.cache is not None:
            hit = self.cache.get(self.model_sha256, "dll_text_logprobs", cache_key)
            if hit is not None:
                return hit

        toks = self.tokenize(text, add_special=True, parse_special=False)
        if len(toks) < 2:
            return {"n_tokens": 0, "sum_nats": 0.0, "mean_nats": 0.0, "ppl": 1.0, "func_ppl": 1.0, "content_ppl": 1.0, "token_lps": [], "pieces": []}

        logits = self.forward_logits(toks[:-1])  # row i predicts toks[i+1]
        targets = np.array(toks[1:], dtype=np.int64)
        # Numerically stable log-softmax per row
        row_max = logits.max(axis=1, keepdims=True)
        shifted = logits - row_max
        log_z = np.log(np.exp(shifted).sum(axis=1)) + row_max[:, 0]
        target_logits = logits[np.arange(len(targets)), targets]
        token_lps = (target_logits - log_z).astype(np.float64)

        pieces = [self.piece(t) for t in toks[1:]]
        func_lps = []
        content_lps = []
        for piece_str, lp in zip(pieces, token_lps):
            clean_w = re.sub(r"[^a-zA-Z']", "", piece_str).lower()
            if not clean_w or clean_w in CLOSED_CLASS_CLITICS:
                func_lps.append(float(lp))
            else:
                content_lps.append(float(lp))

        mean_nats = float(np.mean(token_lps))
        func_mean = float(np.mean(func_lps)) if func_lps else mean_nats
        cont_mean = float(np.mean(content_lps)) if content_lps else mean_nats

        out = {
            "n_tokens": len(targets),
            "sum_nats": round(float(np.sum(token_lps)), 6),
            "mean_nats": round(mean_nats, 6),
            "mean_bits": round(-mean_nats / math.log(2.0), 6),
            "ppl": round(math.exp(-max(-20.0, min(0.0, mean_nats))), 4),
            "func_ppl": round(math.exp(-max(-20.0, min(0.0, func_mean))), 4),
            "content_ppl": round(math.exp(-max(-20.0, min(0.0, cont_mean))), 4),
            "content_bits": round(-cont_mean / math.log(2.0), 6),
            "token_lps": [round(float(x), 5) for x in token_lps],
            "pieces": pieces,
        }
        if self.cache is not None:
            self.cache.put(self.model_sha256, "dll_text_logprobs", cache_key, out)
        return out

    def conditional_logprob(self, context_prefix: str, continuation: str) -> Dict[str, Any]:
        """Exact conditional log P(continuation | context_prefix) using longest-common-prefix token boundary."""
        cache_key = {"ctx": context_prefix, "cont": continuation}
        if self.cache is not None:
            hit = self.cache.get(self.model_sha256, "dll_cond_logprob", cache_key)
            if hit is not None:
                return hit

        ctx = context_prefix.rstrip()
        full = (ctx + " " + continuation.lstrip()) if ctx else continuation.lstrip()
        ctx_toks = self.tokenize(ctx, add_special=True, parse_special=False) if ctx else [self.bos_id]
        full_toks = self.tokenize(full, add_special=True, parse_special=False)

        lcp = 0
        for a, b in zip(ctx_toks, full_toks):
            if a == b:
                lcp += 1
            else:
                break
        start_pred = max(1, lcp)  # index in full_toks where continuation starts

        logits = self.forward_logits(full_toks[:-1])
        targets = np.array(full_toks[1:], dtype=np.int64)
        # Slice only continuation positions (predicting full_toks[start_pred:])
        s_idx = start_pred - 1
        sub_logits = logits[s_idx:]
        sub_targets = targets[s_idx:]
        if len(sub_targets) == 0:
            return {"sum_nats": -30.0, "mean_nats": -10.0, "ppl": 22026.0, "n_tokens": 1}

        row_max = sub_logits.max(axis=1, keepdims=True)
        log_z = np.log(np.exp(sub_logits - row_max).sum(axis=1)) + row_max[:, 0]
        lps = (sub_logits[np.arange(len(sub_targets)), sub_targets] - log_z).astype(np.float64)
        sum_nats = float(np.sum(lps))
        mean_nats = float(np.mean(lps))

        out = {
            "sum_nats": round(sum_nats, 6),
            "mean_nats": round(mean_nats, 6),
            "mean_bits": round(-mean_nats / math.log(2.0), 6),
            "ppl": round(math.exp(-max(-20.0, min(0.0, mean_nats))), 4),
            "n_tokens": int(len(sub_targets)),
        }
        if self.cache is not None:
            self.cache.put(self.model_sha256, "dll_cond_logprob", cache_key, out)
        return out

    def passage_log_probs_matrix(self, text: str) -> Tuple[List[int], np.ndarray]:
        """Return (target_tokens, log_probs_matrix [T, V] float32) for exact full-vocab KL(P_C0 || P_cand)."""
        toks = self.tokenize(text, add_special=True, parse_special=False)
        logits = self.forward_logits(toks[:-1])
        row_max = logits.max(axis=1, keepdims=True)
        shifted = logits - row_max
        log_z = np.log(np.exp(shifted).sum(axis=1, keepdims=True)) + row_max
        return toks[1:], (logits - log_z).astype(np.float32)
