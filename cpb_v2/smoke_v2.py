"""Offline verification of the public package and optional release asset."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from cpb_v12_integrity import validate_edit_fixture, validate_persona_integrity_fixture
from .contract import REFERENCES
from .lora_writer import read_and_verify_v2_lora_gguf
from .probes import GROUPS, _grams, build_probes

ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fixture(name):
    return load(ROOT / "fixtures" / f"cpb_v2_{name}.json")


def require(value, reason):
    if not value:
        raise ValueError(reason)


def check_overlap(data):
    screen = _grams(data["tournament_screen"])
    captures = _grams([data[k] for k in GROUPS])
    require(not screen & captures, "Screen overlaps capture")
    bank = screen | captures | _grams(data["voices"])
    for path in [ROOT.parent / "frozen/dev.json", *ROOT.parent.glob("fixtures/*.json"),
                 *ROOT.glob("fixtures/*.json")]:
        matches = bank & (_grams(load(path)) | _grams(path.read_text(encoding="utf8")))
        require(not matches, f"Probe overlap in {path.name}: {sorted(matches)[:3]}")
    prior = _grams(load(ROOT.parent / "fixtures/cpb_v12_persona.json"))
    source = _grams((ROOT / "probes.py").read_text(encoding="utf8"))
    require(not _grams(fixture("engram_persona")) & (prior | source), "Recall overlap")


def verify_fixtures():
    manifest = load(ROOT / "manifest.json")
    require(manifest["references"] == REFERENCES, "Reference pin mismatch")
    files = {p.name: p for p in ROOT.glob("fixtures/*.json")}
    require(files.keys() == manifest["fixtures"].keys(), "Fixture inventory")
    for name, path in files.items():
        raw = path.read_bytes()
        require(manifest["fixtures"][name] == dict(bytes=len(raw), sha256=sha256(raw).hexdigest()), name)
    ref = REFERENCES["compass_1_v12_reference"]
    raw = (ROOT.parent / ref["path"]).read_bytes()
    require(len(raw) == ref["bytes"] and sha256(raw).hexdigest() == ref["sha256"], "Reference adapter")
    data = build_probes()
    check_overlap(data)
    persona = fixture("engram_persona")
    validate_persona_integrity_fixture(persona)
    for role, signs in {"engineer": ("🐛💛", "💛🐛", "💛", "🐛"), "critic": ("🩷💅", "💅", "🩷")}.items():
        require(signs[0] in persona["records"][role], "Missing recall signature")
        require(all(sign in data["voices"][role + "_emoji"] for sign in signs), "Missing capture signature")
    validate_edit_fixture(load(ROOT.parent / "fixtures/cpb_v12_edit.json"))
    for role, card in persona["records"].items():
        require(900 <= len(card.split()) <= 1050 and len(persona["own_recall"][role]) == 8
                and all(len(q["facets"]) == 2 for q in persona["own_recall"][role])
                and len(persona["cross_contamination"][role]) == 2, role)
    ring = fixture("ringer71")
    require([len(ring[k]) for k in ("leg1", "leg2", "leg3")] == [57, 9, 5], "Ringer counts")
    require(len({x["id"] for leg in ring.values() for x in leg}) == 71, "Ringer IDs")
    require({k: len(x) for k, x in fixture("surfaces").items()} ==
            dict(hr_test=12, protest_12=12, heldout_e5_bait=4), "Surface counts")
    pe = fixture("pe_rp")
    require(len(pe["probes"]) == len(pe["decodes"]) == 4, "Calibration counts")
    return dict(fixtures=len(files), capture=sum(GROUPS.values()), screen=len(data["tournament_screen"]),
                overlap=0)


def verify_sidecar(path):
    pin = REFERENCES["gen2_release_sidecar"]
    require(Path(path).stat().st_size == pin["bytes"], "Release size mismatch")
    info = read_and_verify_v2_lora_gguf(path)
    require(info["sha256"] == pin["sha256"], "Release digest mismatch")
    meta = info["metadata"]
    require(meta["gen2.base_sha256"] == REFERENCES["stock_c0"]["sha256"]
            and meta["adapter.lora.alpha"] == 1 and meta["gen2.edit_id"] == pin["edit_id"]
            and meta["gen2.fixture_sha256"] == pin["fixture_sha256"], "Release header")
    expected = {f"blk.{layer}.{proj}.weight": pin[band+"_rank"] for band in ("mid", "late")
                for layer in pin[band+"_layers"] for proj in pin["projections"]}
    require({r["base_tensor"]: r["rank"] for r in info["tensors"]} == expected, "Release inventory")
    return dict(matrices=len(expected), tensors=2*len(expected), bytes=info["size_bytes"],
                sha256=info["sha256"], winner=pin["winner"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sidecar", type=Path)
    args = parser.parse_args()
    result = verify_fixtures()
    if args.sidecar:
        result["sidecar"] = verify_sidecar(args.sidecar)
    print(json.dumps(result, indent=2))
