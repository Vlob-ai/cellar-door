"""CPB v1.2 offline checks and live evaluation.

Supply --backend module:factory for live use. factory(mode) returns a dict:
screen: c0, doses={label: (positive_dose, engine)}, optional screen kwargs.
evaluate: c0, candidate, optional persona fixture, edit_records, pillar_reports
(pair of v1 metric dicts). The factory owns model loading and identity checks.

An engine implements generate(system, alternating_turn_strings, temperature=,
seed=) -> str on a fresh history. C0 has a pinned model_id and list_adapters().
Screen engines also implement render(system, turns), passage_log_probs_matrix
(text) -> (target_ids, numpy log probabilities), conditional_logprob(ctx, reply)
-> dict with mean_nats. For ordinary continuations C0 must expose token_lps
and pieces from that call or tokenize/forward_logits/piece for exact prefill.
For adapters both engines expose tokenize/forward_logits or passage_logits_matrix
(text) -> (targets, full raw logits). The adapter implements set_scale(float).
Matched controls need frobenius_norm.
"""

import argparse
import importlib
import json
import unittest
from pathlib import Path

from smoke import verify_freeze_manifest

from cpb_v12_gates import (
    audit_pillar_d_v12,
    select_dose_tournament_v12,
    validate_sentinel_fixture,
    verify_zero_5gram_overlap,
)
from cpb_v12_integrity import (
    evaluate_exact_edit_and_grammar_leg,
    evaluate_persona_integrity_leg,
    validate_edit_fixture,
    validate_persona_integrity_fixture,
)

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fixtures():
    verify_freeze_manifest()
    return {
        k: read(ROOT / "fixtures" / f"cpb_v12_{k}.json")
        for k in ("sentinel", "edit", "persona")
    }


def reference_banks():
    paths = [ROOT / "frozen/dev.json", ROOT / "fixtures/task_b8_dev_v11.json"]
    for name in (
        "causal_patch_32",
        "critic_contrast",
        "docent_contrast",
        "engineer_contrast",
        "receivers",
        "screen",
        "layered12",
    ):
        path = ROOT / "fixtures" / (name + ".json")
        if path.is_file():
            paths.append(path)
    return {p.relative_to(ROOT).as_posix(): read(p) for p in paths}


def verify_fixtures(data):
    validate_sentinel_fixture(data["sentinel"])
    validate_edit_fixture(data["edit"])
    validate_persona_integrity_fixture(data["persona"])
    counts = verify_zero_5gram_overlap(data, reference_banks())
    for i, (name, fixture) in enumerate(data.items()):
        for other in list(data)[:i]:
            counts[name + " vs " + other] = verify_zero_5gram_overlap(
                fixture, {other: data[other]}
            )[other]
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "mode", choices=("verify-fixtures", "selftest", "screen", "evaluate")
    )
    parser.add_argument("--backend", help="module:factory")
    args = parser.parse_args(argv)
    if args.mode == "selftest":
        suite = unittest.defaultTestLoader.discover(
            str(ROOT), pattern="test_cpb_v12_process_gates.py"
        )
        return int(not unittest.TextTestRunner().run(suite).wasSuccessful())
    data = fixtures()
    result = verify_fixtures(data)
    success = True
    if args.mode != "verify-fixtures":
        if not args.backend or ":" not in args.backend:
            parser.error("live modes require --backend module:factory")
        module, factory = args.backend.split(":")
        options = getattr(importlib.import_module(module), factory)(args.mode)
        if args.mode == "screen":
            result = select_dose_tournament_v12(
                data["sentinel"], edit_fixture=data["edit"], **options
            )
            success = result["selected"] is not None
        else:
            engines = options["c0"], options["candidate"]
            persona = options.get("persona", data["persona"])
            validate_persona_integrity_fixture(persona)
            result = {
                "edit": evaluate_exact_edit_and_grammar_leg(
                    data["edit"], *engines, records=options.get("edit_records")
                ),
                "persona": evaluate_persona_integrity_leg(persona, *engines),
            }
            success = all(r["passed"] for r in result.values())
            if "pillar_reports" in options:
                result["pillar_D"] = audit_pillar_d_v12(
                    *options["pillar_reports"], subject_m=options.get("subject_report")
                )
                success &= not result["pillar_D"]["any_veto_triggered"]
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(not success)


if __name__ == "__main__":
    raise SystemExit(main())
