"""Isolated side-by-side b13526 llama-server lifecycle & cached HTTP client for CPB-v1.

Safety & isolation guarantees:
- Checks nvidia-smi before startup; refuses to start if GPU load >= 85% or free VRAM < CPB_MIN_FREE_MIB.
- Reads local model files without modifying them.
- Runs headless (CREATE_NO_WINDOW) on ephemeral 127.0.0.1 loopback ports with --no-mmproj and
  native chat templates, and terminates cleanly in finally blocks.
- Caches all deterministic logprob and seeded chat responses in cache/responses.sqlite3
  keyed by (model_sha256, op_type, request_sha256) for exact reproducibility and zero lost work.
"""
from __future__ import annotations

import hashlib
import json
import math
import socket
import sqlite3
import subprocess as sp
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
import settings
from settings import MIN_FREE_MIB, BIN
from smoke import BASE_SHA256, SIDECAR_SHA256
PROJECT_ROOT = ROOT
SERVER_EXE = BIN / "llama-server.exe"
from settings import DRIVER, SUBJECT, DRIVER_SHA256
CACHE_DIR = ROOT / "cache"
CACHE_DB = CACHE_DIR / "responses.sqlite3"
LOGS_DIR = CACHE_DIR / "server_logs"


def query_gpu_state() -> Tuple[int, int, int]:
    """Return (free_mib, total_mib, gpu_util_pct) via nvidia-smi."""
    out = sp.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.free,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        creationflags=getattr(sp, "CREATE_NO_WINDOW", 0),
    ).decode("utf-8", "replace").strip()
    first = out.splitlines()[0]
    free_s, tot_s, util_s = [x.strip() for x in first.split(",")[:3]]
    return int(float(free_s)), int(float(tot_s)), int(float(util_s))


def verify_model_identity(model_path: Path) -> str:
    if not model_path.is_file():
        raise FileNotFoundError(f"Model GGUF not found: {model_path}")
    h = hashlib.sha256()
    with model_path.open("rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            h.update(chunk)
    digest = h.hexdigest()
    if model_path.resolve() == DRIVER and digest != DRIVER_SHA256:
        raise ValueError("Frozen C0 driver digest mismatch")
    return digest


def checked_scale(scale):
    scale = float(scale)
    if not math.isfinite(scale) or scale != round(scale, 6):
        raise ValueError("LoRA scale must be finite with at most six decimal places")
    return scale


def model_digest(base, adapter, scale):
    if adapter == SIDECAR_SHA256 and base != BASE_SHA256:
        raise ValueError("Reference adapter requires the pinned base")
    if adapter is None or checked_scale(scale) == 0:
        return base
    combo = f"{base}:lora={adapter}:scale={scale:.6f}"
    return hashlib.sha256(combo.encode()).hexdigest()


def candidate_digest(path):
    adapter = verify_model_identity(settings.ADAPTER) if settings.ADAPTER else None
    return model_digest(verify_model_identity(path), adapter, settings.ADAPTER_SCALE)


class ResponseCache:
    """Thread-safe SQLite response cache for seeded completions and deterministic logprobs."""

    def __init__(self, db_path: Path = CACHE_DB) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self.lock = threading.Lock()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache (
                    model_sha256 TEXT NOT NULL,
                    op_type TEXT NOT NULL,
                    req_sha256 TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_ts REAL NOT NULL,
                    PRIMARY KEY (model_sha256, op_type, req_sha256)
                )
                """
            )

    def get(self, model_sha: str, op_type: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        req_sha = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        with self.lock, sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT response_json FROM cache WHERE model_sha256=? AND op_type=? AND req_sha256=?",
                (model_sha, op_type, req_sha),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, model_sha: str, op_type: str, payload: Dict[str, Any], response: Dict[str, Any]) -> None:
        req_sha = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        raw = json.dumps(response, ensure_ascii=False)
        with self.lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO cache (model_sha256, op_type, req_sha256, response_json, created_ts) VALUES (?, ?, ?, ?, ?)",
                (model_sha, op_type, req_sha, raw, time.time()),
            )


class LlamaServer:
    """Context-managed headless b13526 llama-server runner with response caching."""

    def __init__(
        self,
        model_path: Path,
        label: str,
        ctx_size: int = 8192,
        n_parallel: int = 4,
        use_cache: bool = True,
        cpu_projector: Optional[Path] = None,
        lora_path: Optional[Path] = None,
        lora_scale: float = 1.0,
    ) -> None:
        self.model_path = Path(model_path)
        self.cpu_projector = cpu_projector
        self.label = label
        self.base_model_sha256 = verify_model_identity(self.model_path)
        self.lora_path = Path(lora_path).resolve() if lora_path else None
        self.lora_sha256 = verify_model_identity(self.lora_path) if self.lora_path else None
        self.lora_scale = checked_scale(lora_scale)
        self.reference_chat = self.base_model_sha256 == BASE_SHA256 and (
            settings.ADAPTER is not None or self.lora_path is not None
        )
        self.ctx_size = ctx_size
        self.n_parallel = n_parallel
        model_digest(self.base_model_sha256, self.lora_sha256, self.lora_scale)
        self.cache = ResponseCache() if use_cache else None
        self.port: int = 0
        self.base_url: str = ""
        self.proc: Optional[sp.Popen] = None
        self._log_handle = None

    @property
    def model_sha256(self) -> str:
        return model_digest(self.base_model_sha256, self.lora_sha256, self.lora_scale)

    def __enter__(self) -> "LlamaServer":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def start(self) -> None:
        if not SERVER_EXE.is_file():
            raise FileNotFoundError(f"b13526 server missing: {SERVER_EXE}")

        free_mib, total_mib, util_pct = query_gpu_state()
        for _ in range(4):
            if util_pct < 85 and free_mib >= MIN_FREE_MIB:
                break
            time.sleep(2.0)
            free_mib, total_mib, util_pct = query_gpu_state()
        if util_pct >= 85 or free_mib < MIN_FREE_MIB:
            raise RuntimeError(
                f"GPU busy or insufficient VRAM (free={free_mib}/{total_mib} MiB, util={util_pct}%). Refusing to launch."
            )

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.base_url = f"http://127.0.0.1:{self.port}"

        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        log_file = LOGS_DIR / f"{self.label}_{int(time.time())}.log"
        self._log_handle = log_file.open("wb")

        cmd = [
            str(SERVER_EXE),
            "-m", str(self.model_path),
            "-c", str(self.ctx_size),
            "-ngl", "all",
            "--fit", "off",
            "-np", str(self.n_parallel),
            "-kvu",
            *(["--mmproj", str(self.cpu_projector), "--no-mmproj-offload"]
              if self.cpu_projector else ["--no-mmproj"]),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--no-webui",
            "--no-warmup",
            "-t", "8",
        ]

        if self.reference_chat:
            cmd.extend(["--reasoning-effort", "low", "--no-reasoning-preserve"])
        if self.lora_path:
            cmd.extend(["--lora", str(self.lora_path)])

        try:
            self.proc = sp.Popen(
                cmd,
                stdout=self._log_handle,
                stderr=sp.STDOUT,
                creationflags=getattr(sp, "CREATE_NO_WINDOW", 0),
            )
            for _ in range(180):
                if self.proc.poll() is not None:
                    raise RuntimeError(f"llama-server ({self.label}) exited early with code {self.proc.returncode}; see {log_file}")
                try:
                    with urllib.request.urlopen(self.base_url + "/health", timeout=2.0) as resp:
                        if resp.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError(f"Server health check failed for {self.label}")
            if self.lora_path:
                self._activate_adapter()
        except Exception:
            self.stop()
            raise

    def _activate_adapter(self):
        self._post_json("/lora-adapters", [{"id": 0, "scale": self.lora_scale}], timeout=30.0)
        with urllib.request.urlopen(self.base_url + "/lora-adapters", timeout=30.0) as resp:
            rows = json.load(resp)
        if (len(rows) != 1 or rows[0]["id"] != 0
                or not math.isclose(float(rows[0]["scale"]), self.lora_scale, rel_tol=1e-6)):
            raise RuntimeError("LoRA adapter readback mismatch")

    def stop(self) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=15)
                except sp.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
            self.proc = None
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None
        # Allow CUDA driver 1.5s to release VRAM cleanly before next phase
        time.sleep(1.5)

    def _post_json(self, path: str, payload: Any, timeout: float = 180.0) -> Any:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def tokenize(self, text: str, add_special: bool = False) -> List[int]:
        res = self._post_json("/tokenize", {"content": text, "add_special": add_special}, timeout=30.0)
        return [int(t) for t in res["tokens"]]

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.80,
        min_p: float = 0.05,
        max_tokens: int = 180,
        seed: int = 101,
        json_schema: Optional[Dict[str, Any]] = None,
        top_p: float = 1.0,
    ) -> Dict[str, Any]:
        cache_payload: Dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
            "min_p": min_p if temperature > 0 else 0.0,
            "max_tokens": max_tokens,
            "seed": seed,
            "json_schema": json_schema,
        }
        if self.reference_chat:
            cache_payload["protocol"] = "low-reasoning-prefill"
        if abs(top_p - 1.0) > 1e-9:
            cache_payload["top_p"] = round(float(top_p), 6)
        if self.cache is not None:
            hit = self.cache.get(self.model_sha256, "cpb_native_chat_v12", cache_payload)
            if hit is not None:
                return hit

        rendered = self._post_json(
            "/apply-template",
            {"messages": messages, **({"chat_template_kwargs": {"reasoning_effort": "low"}}
                                     if self.reference_chat else {})},
            timeout=30.0,
        )["prompt"]

        if self.reference_chat and rendered.endswith("<|start|>assistant"):
            rendered += " to=user<|message|>"
        comp_payload: Dict[str, Any] = {
            "prompt": rendered,
            "n_predict": max_tokens,
            "temperature": temperature,
            "min_p": min_p if temperature > 0 else 0.0,
            "top_p": float(top_p) if temperature > 0 else 1.0,
            "seed": seed,
        }
        if json_schema is not None:
            comp_payload["json_schema"] = json_schema
        if self.reference_chat:
            comp_payload["stop"] = ["<|eot|>", "<|eom|>", "<|start|>"]

        raw = self._post_json("/completion", comp_payload, timeout=240.0)
        content = (raw.get("content") or "").strip()
        finish = "stop" if raw.get("stopped_eos") or raw.get("stopped_word") else "length"

        # If a json_schema call hit max_tokens before closing valid JSON, retry once with 2.5x token ceiling before caching
        if json_schema is not None:
            needs_retry = finish == "length"
            if not needs_retry:
                try:
                    json.loads(content)
                except json.JSONDecodeError:
                    needs_retry = True
            if needs_retry:
                comp_payload["n_predict"] = max(512, max_tokens * 2)
                raw = self._post_json("/completion", comp_payload, timeout=240.0)
                content = (raw.get("content") or "").strip()
                finish = "stop" if raw.get("stopped_eos") or raw.get("stopped_word") else "length"

        out = {
            "content": content,
            "raw_content": raw.get("content") or "",
            "prompt_context": rendered,
            "finish_reason": finish,
            "tokens_predicted": raw.get("tokens_predicted", 0),
            "tokens_evaluated": raw.get("tokens_evaluated", 0),
            "timings": raw.get("timings", {}),
        }
        if self.cache is not None:
            # Never cache broken JSON for schema-constrained calls
            can_cache = True
            if json_schema is not None:
                try:
                    json.loads(content)
                except json.JSONDecodeError:
                    can_cache = False
            if can_cache:
                self.cache.put(self.model_sha256, "cpb_native_chat_v12", cache_payload, out)
        return out
