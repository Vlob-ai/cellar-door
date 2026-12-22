"""Offline source and frozen data preflight. Requires only Python 3.11."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERSION = "CPB-v1.2-public"


SIDECAR = "cellar-door-sidecar.gguf"
SIDECAR_SHA256 = "cf9531eed5f92bd6aafdb60387215a47486645ed6ca6df80f6b60db193f81013"
BASE_SHA256 = "46f1b94507d91fe7ffe943504e99e6c82dd763ba7cb380de85d9f6cbca16719a"


def verify_sidecar(raw):
    if len(raw) != 1_648_000 or hashlib.sha256(raw).hexdigest() != SIDECAR_SHA256:
        raise ValueError("Reference sidecar integrity failure")


def verify_freeze_manifest(root=ROOT):
    path = root / "frozen/freeze_manifest.json"
    manifest = json.loads(path.read_bytes())
    expected = {"bucket1.json", "cliche_lexicon.json"}
    for folder in ("frozen", "fixtures"):
        expected.update(p.relative_to(root).as_posix()
                        for p in (root / folder).rglob("*.json") if p != path)
    if manifest["battery_version"] != VERSION or set(manifest["files"]) != expected:
        raise ValueError("Unexpected release version or fixture inventory")
    for name, meta in manifest["files"].items():
        raw = (root / name).read_bytes()
        if len(raw) != meta["bytes"] or hashlib.sha256(raw).hexdigest() != meta["sha256"]:
            raise ValueError(f"Fixture integrity failure: {name}")
        json.loads(raw)
    dev = json.loads((root / "frozen/dev.json").read_bytes())
    register = json.loads((root / "fixtures/task_b8_dev_v11.json").read_bytes())
    counts = [len(register[k]) for k in ("B8a", "B8b", "B8c", "B8d_mirror", "B8d_triad")]
    if dev["battery_version"] != VERSION or dev["split"] != "Dev" or counts != [20, 8, 10, 10, 8]:
        raise ValueError("Unexpected split, version or register fixture counts")
    return dev


if __name__ == "__main__":
    for source in ROOT.glob("*.py"):
        compile(source.read_bytes(), source.name, "exec")
    verify_freeze_manifest()
    verify_sidecar((ROOT / SIDECAR).read_bytes())
    print("Python sources, public Dev fixtures and reference sidecar verified")
