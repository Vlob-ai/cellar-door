from pathlib import Path
import os
ROOT = Path(__file__).resolve().parent
def path(key, default):
    return Path(os.environ.get("CPB_" + key, ROOT / default)).expanduser().resolve()
ASSETS = path("ASSETS", "assets")
MINILM = path("MINILM", "models/all-MiniLM-L6-v2")
BIN = path("BIN", "runtime")

DRIVER = path("DRIVER", "models/driver.gguf")
SUBJECT = path("SUBJECT", "models/subject.gguf")
CANDIDATE = path("CANDIDATE", "models/candidate.gguf")
DRIVER_SHA256 = os.environ.get("CPB_DRIVER_SHA256", "").strip().lower()
MIN_FREE_MIB = int(os.environ.get("CPB_MIN_FREE_MIB", "18500"))

ADAPTER = path("ADAPTER", "") if os.environ.get("CPB_ADAPTER", "").strip() else None
ADAPTER_SCALE = float(os.environ.get("CPB_ADAPTER_SCALE", "1.0"))


def adapter_options(tag):
    # All three roles may point to the same base file.
    if tag == "CANDIDATE" and ADAPTER is not None:
        return {"lora_path": ADAPTER, "lora_scale": ADAPTER_SCALE}
    return {}
