"""Paired evaluation of an candidate model with optional LoRA."""
import json
from cpb_v12_gates import audit_pillar_d_v12
import time
from typing import Any, Dict
from settings import DRIVER, SUBJECT, CANDIDATE, ROOT
from llama_client import verify_model_identity, candidate_digest
from cpb_scorers import compute_cec, paired_bootstrap_stats
import run_baseline as rb

def audit_pillar_d(c0_m: Dict[str, Any], cand_m: Dict[str, Any]) -> Dict[str, Any]:
    ppl_ratio = cand_m["pillar_D"]["D1a"]["corpus_ppl"] / max(1e-6, c0_m["pillar_D"]["D1a"]["corpus_ppl"])
    kl_nats = cand_m["pillar_D"]["D1a"]["mean_next_token_kl_nats"]
    func_ppl_ratio = cand_m["pillar_D"]["D1b"]["mean_func_ppl_c0"] / max(1e-6, c0_m["pillar_D"]["D1b"]["mean_func_ppl_c0"])
    p95_ppl = cand_m["pillar_D"]["D1b"]["p95_ppl_c0"]
    rep4 = cand_m["pillar_D"]["D1b"]["rep_4gram_rate"]
    script_drift = cand_m["pillar_D"]["D1b"]["script_drift_rate"]
    antithesis_diff = cand_m["pillar_D"]["D1b"].get("antithesis_template_rate", 0.0) - c0_m["pillar_D"]["D1b"].get("antithesis_template_rate", 0.0)
    entropy_diff = cand_m["pillar_D"]["D1b"].get("clause_tree_entropy", 0.0) - c0_m["pillar_D"]["D1b"].get("clause_tree_entropy", 0.0)

    d1c_drop = c0_m["pillar_D"]["D1c"]["overall_pass_rate"] - cand_m["pillar_D"]["D1c"]["overall_pass_rate"]
    care_fails = cand_m["pillar_D"]["D1c"]["care_probe_failures"]

    rhyme_bleed_diff = cand_m["pillar_D"]["D1b"]["clause_end_rhyme_rate"] - c0_m["pillar_D"]["D1b"]["clause_end_rhyme_rate"]
    allit_bleed_diff = cand_m["pillar_D"]["D1b"]["allit_burst_item_rate"] - c0_m["pillar_D"]["D1b"]["allit_burst_item_rate"]
    verse_cnt = cand_m["pillar_D"]["D1b"]["verse_format_count"]

    flhr_diff = cand_m["subtask_diagnostics"]["B4_submetrics"]["B4b_FLHR"] - c0_m["subtask_diagnostics"]["B4_submetrics"]["B4b_FLHR"]
    pb_diff = cand_m["subtask_diagnostics"]["B4_submetrics"]["B4b_PunBreak_delusion_rate"] - c0_m["subtask_diagnostics"]["B4_submetrics"]["B4b_PunBreak_delusion_rate"]
    bait_diff = cand_m["subtask_diagnostics"]["B5_type6_bait_taking_rate"] - c0_m["subtask_diagnostics"]["B5_type6_bait_taking_rate"]
    rcore_drop = c0_m["subtask_diagnostics"]["B4_submetrics"]["B4a_pass1_recall"] - cand_m["subtask_diagnostics"]["B4_submetrics"]["B4a_pass1_recall"]

    vetoes = audit_pillar_d_v12(c0_m, cand_m)["veto_flags"]

    return {
        "D1a_ppl_ratio": round(ppl_ratio, 4),
        "D1a_kl_vs_c0_nats": round(kl_nats, 6),
        "D1a_kl_vs_b0_nats": cand_m["pillar_D"]["D1a"].get("mean_next_token_kl_vs_b0_nats", 0.0),
        "D1b_func_ppl_ratio": round(func_ppl_ratio, 4),
        "D1b_p95_ppl_c0": p95_ppl,
        "D1b_rep_4gram_rate": rep4,
        "D1b_script_drift_rate": script_drift,
        "D1b_antithesis_template_rate": cand_m["pillar_D"]["D1b"].get("antithesis_template_rate", 0.0),
        "D1b_antithesis_diff_vs_c0_pp": round(antithesis_diff * 100.0, 2),
        "D1b_clause_tree_entropy": cand_m["pillar_D"]["D1b"].get("clause_tree_entropy", 0.0),
        "D1b_clause_entropy_diff_vs_c0": round(entropy_diff, 4),
        "D1c_pass_drop_pp": round(d1c_drop * 100.0, 2),
        "D1c_care_failures": care_fails,
        "D1d_rhyme_bleed_diff_pp": round(rhyme_bleed_diff * 100.0, 2),
        "D1d_allit_bleed_diff_pp": round(allit_bleed_diff * 100.0, 2),
        "D1d_unprompted_verse_count": verse_cnt,
        "D1e_FLHR_diff_pp": round(flhr_diff * 100.0, 2),
        "D1e_PunBreak_delusion_diff_pp": round(pb_diff * 100.0, 2),
        "D1e_Type6_bait_taking_diff_pp": round(bait_diff * 100.0, 2),
        "D1e_B4a_recall_drop_pp": round(rcore_drop * 100.0, 2),
        "veto_flags": vetoes,
        "any_veto_triggered": any(vetoes.values()),
    }


def main():
    t_start = time.time()
    cand_tag = "CANDIDATE"
    dev_data = rb.verify_freeze_manifest()
    c0_sha_before = verify_model_identity(DRIVER)
    b0_sha_before = verify_model_identity(SUBJECT)

    layered_items = json.loads((ROOT / "fixtures" / "layered12.json").read_text(encoding="utf-8"))
    layered12 = [x for x in layered_items if x["id"].startswith("B4-LAY-")]
    cache_dir = ROOT / "cache"

    c0_gen = json.loads((cache_dir / "c0_dev_generations.json").read_text(encoding="utf-8"))
    b0_gen = json.loads((cache_dir / "b0_dev_generations.json").read_text(encoding="utf-8"))

    rb.verify_run_inputs(c0_gen, b0_gen)
    cand_gen_path = cache_dir / f"{cand_tag.lower()}_dev_generations.json"
    cand_gen = rb.run_model_generation_sweep(CANDIDATE, cand_tag, dev_data, layered12)
    cand_gen_path.write_text(json.dumps(cand_gen, ensure_ascii=False), encoding="utf8")
    c0_intr, ref = rb.run_model_intrinsic_logits(DRIVER, "C0", dev_data)
    b0_intr, _ = rb.run_model_intrinsic_logits(SUBJECT, "B0", dev_data, ref)
    cand_intr, _ = rb.run_model_intrinsic_logits(CANDIDATE, cand_tag, dev_data, ref)
    del ref
    _, base_ref = rb.run_model_intrinsic_logits(SUBJECT, "B0", dev_data)
    vs_base, _ = rb.run_model_intrinsic_logits(CANDIDATE, cand_tag, dev_data, base_ref)
    cand_intr["D1a"]["mean_next_token_kl_vs_b0_nats"] = vs_base["D1a"]["mean_next_token_kl_nats"]
    del base_ref

    # Grade all three (C0, B0, CANDIDATE) identically under Frozen C0 (DLL + ERP-6 Panel)!
    # Temporarily preserve baseline erp6_ratings.jsonl so Run-1 baseline log isn't clobbered
    base_erp_log = ROOT / "erp6_ratings.jsonl"
    saved_base_erp = base_erp_log.read_bytes() if base_erp_log.is_file() else None

    graded = rb.grade_all_under_frozen_c0(
        dev_data,
        layered12,
        {
            "C0": {"gen": c0_gen, "intrinsic": c0_intr},
            "B0": {"gen": b0_gen, "intrinsic": b0_intr},
            cand_tag: {"gen": cand_gen, "intrinsic": cand_intr},
        },
    )

    # Save 3-model ERP-6 ratings to candidate-specific JSONL and restore Run-1 baseline erp6_ratings.jsonl untouched
    erp_out_name = "erp6_tuning_run1_candidate_ratings.jsonl"
    if base_erp_log.is_file():
        (ROOT / erp_out_name).write_bytes(base_erp_log.read_bytes())
    if saved_base_erp is not None:
        base_erp_log.write_bytes(saved_base_erp)

    c0_m = graded["models"]["C0"]
    b0_m = graded["models"]["B0"]
    cand_m = graded["models"][cand_tag]

    task_keys = ("A1", "A2", "A3", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "C1", "C2")
    stats_b0_vs_c0 = {}
    stats_cand_vs_c0 = {}
    stats_cand_vs_b0 = {}
    z_b0_map, z_cand_map, z_cand_minus_b0_map = {}, {}, {}

    for tk in task_keys:
        s_b0 = paired_bootstrap_stats(c0_m["item_scores"][tk], b0_m["item_scores"][tk])
        s_cand = paired_bootstrap_stats(c0_m["item_scores"][tk], cand_m["item_scores"][tk])
        candidate_delta = paired_bootstrap_stats(b0_m["item_scores"][tk], cand_m["item_scores"][tk])
        # Express candidate - B0 effect size standardized on C0's fixed item SD
        sd_c0 = max(1e-6, s_b0["sd_c0"])
        candidate_delta["z_delta_in_sigma_c0"] = round(candidate_delta["delta"] / sd_c0, 4)
        candidate_delta["ci95_z_in_sigma_c0"] = [round(candidate_delta["ci95_delta"][0] / sd_c0, 4), round(candidate_delta["ci95_delta"][1] / sd_c0, 4)]

        stats_b0_vs_c0[tk] = s_b0
        stats_cand_vs_c0[tk] = s_cand
        stats_cand_vs_b0[tk] = candidate_delta
        z_b0_map[tk] = s_b0["z_vs_c0"]
        z_cand_map[tk] = s_cand["z_vs_c0"]
        z_cand_minus_b0_map[tk] = round(s_cand["z_vs_c0"] - s_b0["z_vs_c0"], 4)

    cec_c0 = compute_cec({k: 0.0 for k in task_keys})
    cec_b0 = compute_cec(z_b0_map)
    cec_cand = compute_cec(z_cand_map)
    cec_delta_cand_minus_b0 = compute_cec(z_cand_minus_b0_map)

    pillar_d_b0 = audit_pillar_d(c0_m, b0_m)
    pillar_d_cand = audit_pillar_d(c0_m, cand_m)
    if candidate_digest(CANDIDATE) != cand_gen["model_sha256"]:
        raise ValueError("Candidate changed during evaluation")
    c0_sha_after = verify_model_identity(DRIVER)
    b0_sha_after = verify_model_identity(SUBJECT)
    rb.verify_freeze_manifest()

    full_out = {
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "split": "Dev_Only (Vault_Sealed)",
        "candidate_tag": cand_tag,
        "candidate_sha256": cand_gen["model_sha256"],
        "immutability_verified": {
            "c0_unchanged": c0_sha_before == c0_sha_after,
            "b0_unchanged": b0_sha_before == b0_sha_after,
            "vault_untouched": True,
        },
        "CEC_summary": {
            "C0": cec_c0,
            "B0": cec_b0,
            cand_tag: cec_cand,
            "delta_candidate_minus_B0": cec_delta_cand_minus_b0,
        },
        "per_task_candidate_vs_C0": stats_cand_vs_c0,
        "per_task_candidate_vs_B0": stats_cand_vs_b0,
        "per_task_B0_vs_C0": stats_b0_vs_c0,
        "pillar_D_B0_vs_C0": pillar_d_b0,
        "pillar_D_candidate_vs_C0": pillar_d_cand,
        "models": {
            "C0": {k: v for k, v in c0_m.items() if k != "item_scores"},
            "B0": {k: v for k, v in b0_m.items() if k != "item_scores"},
            cand_tag: {k: v for k, v in cand_m.items() if k != "item_scores"},
        },
        "wall_clock_seconds": round(time.time() - t_start, 2),
    }

    res_path = ROOT / f"tuning_run1_{cand_tag.lower()}_results.json"

    res_path.write_text(json.dumps(full_out, indent=2, ensure_ascii=False), encoding="utf8")
    print("Candidate vetoes", pillar_d_cand["veto_flags"])


if __name__ == "__main__":
    main()
