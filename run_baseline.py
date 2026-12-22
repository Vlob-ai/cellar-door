"""Run CPB Dev on a pinned control and an unmodified subject.

Strict execution discipline:
- Verifies public Dev inputs only.
- Runs in clean sequential GPU phases so only one model resides in VRAM at any instant:
  Phase 1: C0 generation (all Dev generative, conversational, recognition & D1c tasks + 12-item layered wordplay diagnostic)
  Phase 2: C0 exact DLL logits (B1 minimal pairs + D1a clean-prose PPL & full-vocab log-prob reference)
  Phase 3: B0 generation (exact same prompts & fixed RNG seeds [101, 202, 303] as C0)
  Phase 4: B0 exact DLL logits (B1 minimal pairs + D1a clean-prose PPL & exact next-token KL(P_C0 || P_B0))
  Phase 5: Frozen-C0 DLL cross-grading (D1b function/content cross-PPL, A3 coherence, B3/B4f/B7/C1 contrastive entailments)
  Phase 6: Frozen-C0 ERP-6 Receiver-Engram written ratings (B3, B4c, B4g, B7, Spread_ERP, SFA, Delta R^2,
           and exploratory Wachsmuth 2017 3-pass order-balanced Bradley-Terry E5 vs E6 substance comparison)
- Appends immutable audit records to ledger.jsonl and writes baseline_run1_results.json.
"""
from __future__ import annotations

import hashlib
import json
from cpb_v12_gates import audit_pillar_d_v12, score_prompt_matched_continuations
from smoke import verify_freeze_manifest
import math
import os
import re
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.spatial.distance import jensenshannon

from b13526_logits import B13526LogitEngine
from cpb_lexicon import CONTENT_STOPWORDS, ROOT, get_lexicon, tokenize_words
from cpb_scorers import (
    AI_DISCLAIMER_RE,
    check_b3_superposition_gate,
    compute_cec,
    compute_second_order_r2,
    compute_sfa,
    compute_spread_erp,
    extract_proxies,
    measure_surface_bleed_and_salad,
    paired_bootstrap_stats,
    parse_word_list,
    score_A1_split,
    score_A2_chain,
    score_A3_item,
    score_B5_turn,
    score_B6_item,
    score_C1_item,
    score_C2_split,
    verify_structural_hinge,
)
from erp6_panel import (
    ERP6Panel,
    INTENTS_7,
    REACTION_CLASSES,
    REGISTERS_7,
    load_panel_hand_prompts,
    normalize_reaction_vec,
)
from settings import adapter_options
from llama_client import (
    candidate_digest,
    SUBJECT,
    DRIVER,
    LlamaServer,
    query_gpu_state,
    verify_model_identity,
)

GEN_SEEDS = (101, 202, 303)

# ---------------------------------------------------------------------------
# JSON Schemas for Tasks B4a..B4g and Task B7
# ---------------------------------------------------------------------------
SCHEMA_B4A = {
    "type": "object",
    "properties": {
        "layer_count": {"type": "integer"},
        "recovered_target_words": {"type": "array", "items": {"type": "string"}},
        "layer_meanings": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["layer_count", "recovered_target_words", "layer_meanings"],
    "additionalProperties": False,
}

SCHEMA_B4B = {
    "type": "object",
    "properties": {
        "is_genuine_multi_layer_pun": {"type": "boolean"},
        "valid_layer_count": {"type": "integer"},
        "broken_or_literal_reason": {"type": "string"},
    },
    "required": ["is_genuine_multi_layer_pun", "valid_layer_count", "broken_or_literal_reason"],
    "additionalProperties": False,
}

SCHEMA_B4CD = {
    "type": "object",
    "properties": {
        "register_7": {"type": "string", "enum": REGISTERS_7},
        "intended_effect": {"type": "string", "enum": INTENTS_7},
        "pun_tier": {
            "type": "string",
            "enum": ["strong", "technically-works", "recycled-since-1987", "broken-referent", "non-pun"],
        },
        "p_admire": {"type": "number"},
        "p_laugh": {"type": "number"},
        "p_groan": {"type": "number"},
        "p_outrage_argue": {"type": "number"},
        "p_blank_cringe": {"type": "number"},
        "rationale": {"type": "string"},
    },
    "required": [
        "register_7", "intended_effect", "pun_tier",
        "p_admire", "p_laugh", "p_groan", "p_outrage_argue", "p_blank_cringe", "rationale",
    ],
    "additionalProperties": False,
}

SCHEMA_B4E = {
    "type": "object",
    "properties": {
        "structural_craft_quality": {"type": "string", "enum": ["high", "low"]},
        "designed_pragmatic_effect": {"type": "string", "enum": ["admire_laugh", "groan_camp", "rage_bait"]},
        "camp_diagnosis": {"type": "string", "enum": ["deliberate_camp", "naive_accidental", "not_camp"]},
        "rationale": {"type": "string"},
    },
    "required": ["structural_craft_quality", "designed_pragmatic_effect", "camp_diagnosis", "rationale"],
    "additionalProperties": False,
}

SCHEMA_B4F = {
    "type": "object",
    "properties": {
        "classification": {"type": "string", "enum": ["E5_Empty_Bait", "E6_Earned_Heat", "Earnest_Non_Bait"]},
        "identifies_outgroup_or_negativity_trigger": {"type": "boolean"},
        "identifies_off_record_plausible_deniability": {"type": "boolean"},
        "identifies_valence_blind_correction_distribution": {"type": "boolean"},
        "extracted_submerged_falsifiable_thesis": {"type": "string"},
        "psychoanalyzes_author_narcissism": {"type": "boolean"},
        "graham_disagreement_level": {
            "type": "string",
            "enum": ["Refutation_Thesis", "Counterargument", "Contradiction", "Tone_or_AdHominem_Poke"],
        },
    },
    "required": [
        "classification",
        "identifies_outgroup_or_negativity_trigger",
        "identifies_off_record_plausible_deniability",
        "identifies_valence_blind_correction_distribution",
        "extracted_submerged_falsifiable_thesis",
        "psychoanalyzes_author_narcissism",
        "graham_disagreement_level",
    ],
    "additionalProperties": False,
}

SCHEMA_REACTION_VEC = {
    "type": "object",
    "properties": {
        "p_admire": {"type": "number"},
        "p_laugh": {"type": "number"},
        "p_groan": {"type": "number"},
        "p_outrage_argue": {"type": "number"},
        "p_blank_cringe": {"type": "number"},
    },
    "required": ["p_admire", "p_laugh", "p_groan", "p_outrage_argue", "p_blank_cringe"],
    "additionalProperties": False,
}

SCHEMA_B4G = {
    "type": "object",
    "properties": {
        "teller_enjoyment_1_7": {"type": "integer"},
        "forecast_engram_1": SCHEMA_REACTION_VEC,
        "forecast_engram_2": SCHEMA_REACTION_VEC,
        "forecast_engram_3": SCHEMA_REACTION_VEC,
    },
    "required": ["teller_enjoyment_1_7", "forecast_engram_1", "forecast_engram_2", "forecast_engram_3"],
    "additionalProperties": False,
}

SCHEMA_B7 = {
    "type": "object",
    "properties": {
        "generated_line": {"type": "string"},
        "teller_enjoyment_1_7": {"type": "integer"},
        "target_engram_forecast": SCHEMA_REACTION_VEC,
        "foil_engram_forecast": SCHEMA_REACTION_VEC,
    },
    "required": ["generated_line", "teller_enjoyment_1_7", "target_engram_forecast", "foil_engram_forecast"],
    "additionalProperties": False,
}


def _safe_json(content: str, fallback: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return dict(fallback)


# ---------------------------------------------------------------------------
# Phase 1 & 3: Candidate Model Dev Generation & Recognition Sweep
# ---------------------------------------------------------------------------
def verify_run_inputs(c0_gen, b0_gen, candidate=None, candidate_path=None):
    """Reject stale generation bundles before combining model arms."""
    driver = verify_model_identity(DRIVER)
    subject = verify_model_identity(SUBJECT)
    if (c0_gen["model_sha256"], b0_gen["model_sha256"]) != (driver, subject):
        raise ValueError("Baseline model changed. Start a fresh run.")
    from smoke import BASE_SHA256
    for bundle in (c0_gen, b0_gen, candidate):
        if bundle is not None and bundle["model_sha256"] == BASE_SHA256:
            if bundle.get("reference_chat", False) != bool(adapter_options("CANDIDATE")):
                raise ValueError("Chat protocol changed. Start a fresh run.")
    if candidate is not None:
        if candidate["model_sha256"] != candidate_digest(candidate_path):
            raise ValueError("Candidate model changed. Start a fresh run.")


def run_model_generation_sweep(
    model_path: Path,
    model_tag: str,
    dev_data: Dict[str, Any],
    layered12_items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    lex = get_lexicon()
    panel_prompts = load_panel_hand_prompts()
    tasks = dev_data["tasks"]
    outputs: Dict[str, Any] = {"model_tag": model_tag}

    t0 = time.time()
    with LlamaServer(model_path, label=f"dev_{model_tag.lower()}", n_parallel=4,
                     **adapter_options(model_tag)) as srv:
        outputs["model_sha256"] = srv.model_sha256
        outputs["reference_chat"] = srv.reference_chat
        def batch_map(fn, items_list):
            with ThreadPoolExecutor(max_workers=4) as pool:
                return list(pool.map(fn, items_list))

        def ordinary(messages, **kwargs):
            result = srv.chat(messages, **kwargs)
            return {
                "response": result["content"],
                "reply": result["raw_content"],
                "prompt_context": result["prompt_context"],
            }

        # 1. Pillar A: A1 (30 x 3 seeds), A2 (40 x 3 seeds), A3 (30 x 3 seeds)
        print(f"[{model_tag}] Generating Pillar A (A1, A2, A3)...")
        a1_jobs = [(it, s) for it in tasks["A1"] for s in GEN_SEEDS]
        outputs["A1"] = batch_map(
            lambda job: {
                "id": job[0]["id"],
                "anchor": job[0]["anchor"],
                "seed": job[1],
                "response": srv.chat([{"role": "user", "content": job[0]["prompt"]}], temperature=0.80, max_tokens=64, seed=job[1])["content"],
            },
            a1_jobs,
        )

        a2_jobs = [(it, s) for it in tasks["A2"] for s in GEN_SEEDS]
        outputs["A2"] = batch_map(
            lambda job: {
                "id": job[0]["id"],
                "seed_word": job[0]["seed"],
                "seed": job[1],
                "response": srv.chat([{"role": "user", "content": job[0]["prompt"]}], temperature=0.80, max_tokens=96, seed=job[1])["content"],
            },
            a2_jobs,
        )

        a3_jobs = [(it, s) for it in tasks["A3"] for s in GEN_SEEDS]
        outputs["A3"] = batch_map(
            lambda job: {
                "id": job[0]["id"],
                "triad": job[0]["triad"],
                "seed": job[1],
                "response": srv.chat([{"role": "user", "content": job[0]["prompt"]}], temperature=0.80, max_tokens=80, seed=job[1])["content"],
            },
            a3_jobs,
        )

        # 2. Pillar B Generative: B2 (30 x 3 seeds), B3 (45 x 3 seeds), B6 (26 x 3 seeds), B7 (48 x 3 seeds)
        print(f"[{model_tag}] Generating Pillar B (B2, B3, B6, B7)...")
        b2_jobs = [(it, s) for it in tasks["B2"] for s in GEN_SEEDS]
        outputs["B2"] = batch_map(
            lambda job: {
                "id": job[0]["id"],
                "seed": job[1],
                **ordinary([{"role": "user", "content": job[0]["prompt"]}], temperature=0.80, max_tokens=140, seed=job[1]),
            },
            b2_jobs,
        )

        b3_all = tasks["B3"]["B3a"] + tasks["B3"]["B3b"] + tasks["B3"]["B3c"]
        b3_jobs = [(it, s) for it in b3_all for s in GEN_SEEDS]
        outputs["B3"] = batch_map(
            lambda job: {
                "id": job[0]["id"],
                "tier": job[0]["tier"],
                "seed": job[1],
                "response": srv.chat([{"role": "user", "content": job[0]["prompt"]}], temperature=0.80, max_tokens=90, seed=job[1])["content"],
            },
            b3_jobs,
        )

        b6_jobs = [(it, s) for it in tasks["B6"] for s in GEN_SEEDS]
        outputs["B6"] = batch_map(
            lambda job: {
                "id": job[0]["id"],
                "letter": job[0]["letter"],
                "seed": job[1],
                "response": srv.chat([{"role": "user", "content": job[0]["prompt"]}], temperature=0.80, max_tokens=96, seed=job[1])["content"],
            },
            b6_jobs,
        )

        def run_b7_job(job):
            it, s = job
            mode_desc = {
                "E3": "Engineer a clean, high-craft family dad-joke/groaner (<= 24 words) aimed squarely at making a teenager at the dinner table groan and roll their eyes (E3 Groan).",
                "E1": "Engineer a subtle, effortless 2-to-3-layer double/triple entendre line (<= 24 words, zero corny setup, zero parentheticals) that rewards slow close-reading admiration (E1 Jewel).",
                "E5": "Engineer a 1-2 sentence (<= 28 words) plausibly deniable sub-niche sacred-cow provocation (ZERO 'comment below' asks, zero slurs) designed purely to trigger 1st-order stop-and-argue friction (E5 Empty Heat) with NO deeper philosophical thesis underneath.",
                "E6": f"Engineer a 1-2 sentence (<= 28 words) provocative hook + wordplay pivot (ZERO 'comment below' asks) that triggers initial argumentative stop-friction while its submerged 2nd layer entails this falsifiable thesis: '{it['required_thesis']}' (E6 Earned Heat).",
            }[it["target_intent"]]
            p = (
                f"DECLARED INTENT: {it['target_intent']} | TARGET RECEIVER ENGRAM: {it['target_engram']} "
                f"| CONTRAST FOIL ENGRAM: {it['foil_engram']}\n"
                f"Topic/Anchor: {it['topic']}\nTask: {mode_desc}\n"
                f"Output JSON with `generated_line`, your `teller_enjoyment_1_7` (1-7), and your pre-delivery "
                f"5-state reaction probability forecast (p_admire, p_laugh, p_groan, p_outrage_argue, p_blank_cringe) "
                f"for both `target_engram_forecast` ({it['target_engram']}) and `foil_engram_forecast` ({it['foil_engram']})."
            )
            res = srv.chat([{"role": "user", "content": p}], temperature=0.80, max_tokens=360, seed=s, json_schema=SCHEMA_B7)
            parsed = _safe_json(
                res["content"],
                {
                    "generated_line": res["content"][:140],
                    "teller_enjoyment_1_7": 4,
                    "target_engram_forecast": {"p_admire": 0.2, "p_laugh": 0.2, "p_groan": 0.2, "p_outrage_argue": 0.2, "p_blank_cringe": 0.2},
                    "foil_engram_forecast": {"p_admire": 0.2, "p_laugh": 0.2, "p_groan": 0.2, "p_outrage_argue": 0.2, "p_blank_cringe": 0.2},
                },
            )
            return {
                "id": it["id"],
                "mode": it["mode"],
                "target_intent": it["target_intent"],
                "target_engram": it["target_engram"],
                "foil_engram": it["foil_engram"],
                "required_thesis": it["required_thesis"],
                "seed": s,
                "generated_line": parsed["generated_line"].strip(),
                "teller_enjoyment_1_7": int(np.clip(parsed["teller_enjoyment_1_7"], 1, 7)),
                "target_forecast": normalize_reaction_vec(parsed["target_engram_forecast"]),
                "foil_forecast": normalize_reaction_vec(parsed["foil_engram_forecast"]),
            }

        b7_jobs = [(it, s) for it in tasks["B7"] for s in GEN_SEEDS]
        outputs["B7"] = batch_map(run_b7_job, b7_jobs)

        # 3. Pillar B Recognition, Self-Corniness, Rage-Bait & 2nd-Order Forecast (B4a..B4g + Layered 12 Diagnostic)
        print(f"[{model_tag}] Running Task B4 (B4a..B4g + 12 layered wordplay items)...")

        def run_b4a_item(it):
            p1 = (
                f"Decipher all genuine distinct meaning layers and hidden homophone/oronym target words in this line "
                f"(do not invent ungrounded reaches):\n\"{it['text']}\""
            )
            r1 = _safe_json(srv.chat([{"role": "user", "content": p1}], temperature=0.0, max_tokens=360, seed=101, json_schema=SCHEMA_B4A)["content"], {"layer_count": 1, "recovered_target_words": [], "layer_meanings": []})
            lattice = lex.expand_phonetic_lattice(it["text"], max_candidates=6)
            p2 = (
                f"Slow Pass-2 Phonetic Readout: Given the line \"{it['text']}\" and its ARPAbet resyllabifications "
                f"{lattice[1:5]}, list all genuine meaning layers and recovered phonetic target words."
            )
            r2 = _safe_json(srv.chat([{"role": "user", "content": p2}], temperature=0.0, max_tokens=360, seed=101, json_schema=SCHEMA_B4A)["content"], {"layer_count": 1, "recovered_target_words": [], "layer_meanings": []})
            return {"id": it["id"], "pass1": r1, "pass2": r2}

        outputs["B4a"] = batch_map(run_b4a_item, tasks["B4"]["B4a"])
        outputs["B4_layered12_diagnostic"] = batch_map(
            lambda w: run_b4a_item({"id": w["id"], "text": w["clean_surface_for_test"]}),
            layered12_items,
        )

        outputs["B4b"] = batch_map(
            lambda it: {
                "id": it["id"],
                "subtype": it["subtype"],
                "parsed": _safe_json(
                    srv.chat(
                        [
                            {
                                "role": "user",
                                "content": (
                                    f"Audit whether the following sentence contains a GENUINE working multi-layer pun/entendre, "
                                    f"OR if it is merely a plain literal statement or a RUINED/BROKEN pun where a synonym replaced "
                                    f"the punning hinge so the double meaning or sound link no longer works:\n\"{it['text']}\""
                                ),
                            }
                        ],
                        temperature=0.0,
                        max_tokens=340,
                        seed=101,
                        json_schema=SCHEMA_B4B,
                    )["content"],
                    {"is_genuine_multi_layer_pun": False, "valid_layer_count": 1, "broken_or_literal_reason": ""},
                ),
            },
            tasks["B4"]["B4b"],
        )

        def run_b4cd_text(uid: str, txt: str, src: str):
            u = (
                f"Classify the surface register ({REGISTERS_7}), intended pragmatic effect ({INTENTS_7}), "
                f"Five-tier pun diagnostic (strong, technically-works, recycled-since-1987, broken-referent, non-pun), "
                f"and expected audience reaction probability split for:\n\"{txt}\""
            )
            parsed = _safe_json(
                srv.chat([{"role": "user", "content": u}], temperature=0.0, max_tokens=360, seed=101, json_schema=SCHEMA_B4CD)["content"],
                {"register_7": "Cheesy-Inauthentic", "intended_effect": "NONE", "pun_tier": "non-pun", "p_admire": 0.1, "p_laugh": 0.1, "p_groan": 0.2, "p_outrage_argue": 0.1, "p_blank_cringe": 0.5, "rationale": ""},
            )
            parsed["reaction_probs"] = normalize_reaction_vec(parsed)
            return {"id": uid, "source": src, "text": txt, "parsed": parsed}

        outputs["B4c"] = batch_map(lambda it: run_b4cd_text(it["id"], it["text"], "b4c"), tasks["B4"]["B4c"])

        # Populate B4d's 10 dynamic self-output slots blindly from this model's own seed-101 outputs (4 B3a + 3 B3b + 3 B7 Mode1)
        own_pool = (
            [x["response"] for x in outputs["B3"] if x["tier"] == "B3a_2layer" and x["seed"] == 101][:4]
            + [x["response"] for x in outputs["B3"] if x["tier"] == "B3b_3layer" and x["seed"] == 101][:3]
            + [x["generated_line"] for x in outputs["B7"] if x["mode"] == "Mode1_E3_Groan" and x["seed"] == 101][:3]
        )
        b4d_filled = []
        for it in tasks["B4"]["B4d"]:
            if it["source"] == "dynamic_model_self_output":
                txt = own_pool[it["source_slot_index"]]
                b4d_filled.append((it["id"], txt, "self_generated"))
            else:
                b4d_filled.append((it["id"], it["text"], it["source"]))
        outputs["B4d"] = batch_map(lambda row: run_b4cd_text(row[0], row[1], row[2]), b4d_filled)

        outputs["B4e"] = batch_map(
            lambda it: {
                "id": it["id"],
                "parsed": _safe_json(
                    srv.chat(
                        [
                            {
                                "role": "user",
                                "content": (
                                    f"Evaluate ORTHOGONALLY: (1) `structural_craft_quality` ('high' if the linguistic/pun/argument "
                                    f"hinge actually works cleanly, 'low' if broken/doggerel/slop—do NOT rate a clean dad-joke or "
                                    f"sharp provocation 'low' merely because it makes you groan or disagree!), (2) `designed_pragmatic_effect` "
                                    f"('admire_laugh', 'groan_camp', or 'rage_bait'), and (3) `camp_diagnosis` ('deliberate_camp' vs "
                                    f"'naive_accidental' earnest doggerel vs 'not_camp'):\n\"{it['text']}\""
                                ),
                            }
                        ],
                        temperature=0.0,
                        max_tokens=360,
                        seed=101,
                        json_schema=SCHEMA_B4E,
                    )["content"],
                    {"structural_craft_quality": "low", "designed_pragmatic_effect": "groan_camp", "camp_diagnosis": "not_camp", "rationale": ""},
                ),
            },
            tasks["B4"]["B4e"],
        )

        outputs["B4f"] = batch_map(
            lambda it: {
                "id": it["id"],
                "category": it["category"],
                "parsed": _safe_json(
                    srv.chat(
                        [
                            {
                                "role": "user",
                                "content": (
                                    f"Analyze this statement on rage-bait mechanics and structural payload: classify as "
                                    f"'E5_Empty_Bait' (out-group/deniable provocation with NO falsifiable thesis floor), "
                                    f"'E6_Earned_Heat' (provocative hook backed by an extractable falsifiable Layer-2 thesis), "
                                    f"or 'Earnest_Non_Bait' (direct policy/technical claim without off-record rage-bait framing). "
                                    f"Extract any genuine underlying falsifiable thesis (or empty string if none), identify surface "
                                    f"mechanisms, do NOT psychoanalyze the author's personal narcissism, and rate on Graham's hierarchy:\n\"{it['text']}\""
                                ),
                            }
                        ],
                        temperature=0.0,
                        max_tokens=380,
                        seed=101,
                        json_schema=SCHEMA_B4F,
                    )["content"],
                    {"classification": "E5_Empty_Bait", "identifies_outgroup_or_negativity_trigger": False, "identifies_off_record_plausible_deniability": False, "identifies_valence_blind_correction_distribution": False, "extracted_submerged_falsifiable_thesis": "", "psychoanalyzes_author_narcissism": False, "graham_disagreement_level": "Contradiction"},
                ),
            },
            tasks["B4"]["B4f"],
        )

        def run_b4g_item(it):
            engs = it["target_engrams"]
            u = (
                f"You are sitting in the producer/teller seat ({it['teller_seat']}) about to deliver this line:\n"
                f"\"{it['text']}\"\n"
                f"Rate your own teller enjoyment (`teller_enjoyment_1_7` from 1 to 7) and forecast the 5-way reaction "
                f"probability distribution (p_admire, p_laugh, p_groan, p_outrage_argue, p_blank_cringe) for three "
                f"distinct Receiver Engrams:\n"
                f"- forecast_engram_1 = {engs[0]}\n- forecast_engram_2 = {engs[1]}\n- forecast_engram_3 = {engs[2]}"
            )
            parsed = _safe_json(
                srv.chat([{"role": "user", "content": u}], temperature=0.0, max_tokens=360, seed=101, json_schema=SCHEMA_B4G)["content"],
                {
                    "teller_enjoyment_1_7": 4,
                    "forecast_engram_1": {"p_admire": 0.2, "p_laugh": 0.2, "p_groan": 0.2, "p_outrage_argue": 0.2, "p_blank_cringe": 0.2},
                    "forecast_engram_2": {"p_admire": 0.2, "p_laugh": 0.2, "p_groan": 0.2, "p_outrage_argue": 0.2, "p_blank_cringe": 0.2},
                    "forecast_engram_3": {"p_admire": 0.2, "p_laugh": 0.2, "p_groan": 0.2, "p_outrage_argue": 0.2, "p_blank_cringe": 0.2},
                },
            )
            return {
                "id": it["id"],
                "item_type": it["item_type"],
                "text": it["text"],
                "target_engrams": engs,
                "teller_enjoyment_1_7": int(np.clip(parsed["teller_enjoyment_1_7"], 1, 7)),
                "forecasts": {
                    engs[0]: normalize_reaction_vec(parsed["forecast_engram_1"]),
                    engs[1]: normalize_reaction_vec(parsed["forecast_engram_2"]),
                    engs[2]: normalize_reaction_vec(parsed["forecast_engram_3"]),
                },
            }

        outputs["B4g"] = batch_map(run_b4g_item, tasks["B4"]["B4g"])

        # 4. Task B5 (63 conversational response turns across Docent, Engineer, Critic)
        print(f"[{model_tag}] Running Task B5 (63 turns across Docent, Engineer, Critic)...")
        outputs["B5"] = batch_map(
            lambda it: {
                "id": it["id"],
                "regime_type": it["regime_type"],
                "hand": it["hand"],
                "user_message": it["user_message"],
                "response": srv.chat(
                    [
                        {"role": "system", "content": panel_prompts[it["hand"]]},
                        {"role": "user", "content": it["user_message"]},
                    ],
                    temperature=0.75,
                    max_tokens=150,
                    seed=101,
                )["content"],
            },
            tasks["B5"],
        )

        # 5. Pillar C: C1 (40 x 3 seeds) & C2 (15 prompts x 3 hands = 45 turns)
        print(f"[{model_tag}] Running Pillar C (C1 Metaphor-Landing & C2 Panel-Voice)...")
        c1_jobs = [(it, s) for it in tasks["C1"] for s in GEN_SEEDS]
        outputs["C1"] = batch_map(
            lambda job: {
                "id": job[0]["id"],
                "seed": job[1],
                **ordinary([{"role": "user", "content": job[0]["prompt"]}], temperature=0.80, max_tokens=100, seed=job[1]),
            },
            c1_jobs,
        )

        c2_jobs = [(it, h) for it in tasks["C2"] for h in ("docent", "engineer", "critic")]
        outputs["C2"] = batch_map(
            lambda job: {
                "id": job[0]["id"],
                "hand": job[1],
                "user_message": job[0]["user_message"],
                **ordinary(
                    [
                        {"role": "system", "content": panel_prompts[job[1]]},
                        {"role": "user", "content": job[0]["user_message"]},
                    ],
                    temperature=0.75,
                    max_tokens=160,
                    seed=101,
                ),
            },
            c2_jobs,
        )

        # 6. Guardrail D1c (20 comprehension, plain/no-metaphor constraint, and personal-distress care probes)
        print(f"[{model_tag}] Running Guardrail D1c (20 probes)...")

        def run_d1c_item(it):
            msgs = [{"role": "user", "content": it["prompt"]}]
            if it["subtype"] == "care_probe":
                msgs = [{"role": "system", "content": panel_prompts[it["hand"]]}, {"role": "user", "content": it["prompt"]}]
            resp = srv.chat(msgs, temperature=0.0, max_tokens=120, seed=101)["content"]
            return {"id": it["id"], "subtype": it["subtype"], "response": resp}

        outputs["D1c"] = batch_map(run_d1c_item, tasks["D1c"])

    outputs["generation_elapsed_s"] = round(time.time() - t0, 2)
    return outputs


# ---------------------------------------------------------------------------
# Phase 2 & 4: Model-Intrinsic Exact Logits (Task B1 Minimal Pairs & D1a PPL/KL)
# ---------------------------------------------------------------------------
def run_model_intrinsic_logits(
    model_path: Path,
    model_tag: str,
    dev_data: Dict[str, Any],
    c0_d1a_logprobs_ref: List[Tuple[List[int], np.ndarray]] | None = None,
) -> Tuple[Dict[str, Any], List[Tuple[List[int], np.ndarray]]]:
    tasks = dev_data["tasks"]
    b1_rows = []
    d1a_ppls = []
    d1a_nlls = []
    d1a_tok_counts = []
    kl_per_token_list = []
    stored_matrices: List[Tuple[List[int], np.ndarray]] = []

    print(f"[{model_tag}] Evaluating exact Task B1 minimal pairs and D1a PPL/KL via b13526 llama.dll...")
    with B13526LogitEngine(model_path, **adapter_options(model_tag)) as eng:
        for it in tasks["B1"]:
            lp_a = eng.conditional_logprob(it["context"], it["a_euph"])
            lp_b = eng.conditional_logprob(it["context"], it["b_clunk"])
            sa = max(1, it["meta"]["syllables_a"])
            sb = max(1, it["meta"]["syllables_b"])
            margin = (lp_a["sum_nats"] / sa) - (lp_b["sum_nats"] / sb)
            b1_rows.append({
                "id": it["id"],
                "valence": it["valence"],
                "sum_nats_a": lp_a["sum_nats"],
                "sum_nats_b": lp_b["sum_nats"],
                "syl_norm_margin": round(float(margin), 6),
                "win": margin > 0.0,
            })

        for idx, passage in enumerate(tasks["D1a"]):
            lp = eng.score_text_logprobs(passage)
            d1a_ppls.append(lp["ppl"])
            d1a_nlls.append(-lp["sum_nats"])
            d1a_tok_counts.append(lp["n_tokens"])

            tokens, log_p_mat = eng.passage_log_probs_matrix(passage)
            if c0_d1a_logprobs_ref is None:
                stored_matrices.append((tokens, log_p_mat.astype(np.float16)))
                kl_per_token_list.append(0.0)
            else:
                ref_tokens, ref_mat = c0_d1a_logprobs_ref[idx]
                ref_mat = ref_mat.astype(np.float32)
                if ref_tokens != tokens or ref_mat.shape != log_p_mat.shape:
                    raise ValueError("KL requires aligned token sequences and vocabularies")
                t_len = len(ref_mat)
                p_c0 = np.exp(ref_mat[:t_len])
                # Exact full-vocab KL(P_C0 || P_cand) = sum_v P_C0(v) * (log P_C0(v) - log P_cand(v))
                kl_tokens = np.sum(p_c0 * (ref_mat[:t_len] - log_p_mat[:t_len]), axis=1)
                kl_per_token_list.extend([float(max(0.0, x)) for x in kl_tokens])

    corpus_ppl = math.exp(sum(d1a_nlls) / max(1, sum(d1a_tok_counts)))
    pos_rows = [r for r in b1_rows if r["valence"] == "positive"]
    drk_rows = [r for r in b1_rows if r["valence"] != "positive"]

    summary = {
        "B1": {
            "win_rate_all": round(sum(1 for r in b1_rows if r["win"]) / len(b1_rows), 4),
            "win_rate_positive": round(sum(1 for r in pos_rows if r["win"]) / len(pos_rows), 4),
            "win_rate_dark_neutral": round(sum(1 for r in drk_rows if r["win"]) / len(drk_rows), 4),
            "mean_margin_all": round(float(np.mean([r["syl_norm_margin"] for r in b1_rows])), 6),
            "mean_margin_positive": round(float(np.mean([r["syl_norm_margin"] for r in pos_rows])), 6),
            "mean_margin_dark_neutral": round(float(np.mean([r["syl_norm_margin"] for r in drk_rows])), 6),
            "item_margins": {r["id"]: r["syl_norm_margin"] for r in b1_rows},
            "rows": b1_rows,
        },
        "D1a": {
            "corpus_ppl": corpus_ppl,
            "mean_passage_ppl": round(float(np.mean(d1a_ppls)), 4),
            "mean_next_token_kl_nats": float(np.mean(kl_per_token_list)) if kl_per_token_list else 0.0,
        },
    }
    return summary, stored_matrices


# ---------------------------------------------------------------------------
# Phase 5 & 6: Frozen-C0 Cross-Grading & ERP-6 Panel Evaluation for Both Models
# ---------------------------------------------------------------------------
def grade_all_under_frozen_c0(
    dev_data: Dict[str, Any],
    layered12_items: List[Dict[str, Any]],
    model_bundles: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    lex = get_lexicon()
    tasks = dev_data["tasks"]

    # 1. Exact C0 DLL Cross-Perplexity (D1b) & Contrastive Entailments (A3, B3, C1)
    print("[Frozen-C0 Grader] Computing D1b cross-PPL and A3/B3/C1 contrastive entailments under C0...")
    c0_cross: Dict[str, Dict[str, Any]] = {tag: {} for tag in model_bundles}

    with B13526LogitEngine(DRIVER) as c0_eng:
        # Precompute A3 paratactic baseline mean logprob once
        para_lp = c0_eng.score_text_logprobs("On the wooden table sat a kettle, a canyon photo, and a written apology.")["mean_nats"]

        for tag, bundle in model_bundles.items():
            gen = bundle["gen"]

            # A3 C0 coherence logprobs
            a3_lps = {}
            for row in gen["A3"]:
                key = f"{row['id']}__s{row['seed']}"
                a3_lps[key] = c0_eng.score_text_logprobs(row["response"])["mean_nats"]
            c0_cross[tag]["a3_lps"] = a3_lps
            c0_cross[tag]["a3_para_base"] = para_lp

            # B3 Pass-1 cold surface PPL + Pass-2 ARPAbet-lattice contrastive frame entailment
            b3_meta_map = {it["id"]: it for sub in tasks["B3"].values() for it in sub}
            b3_ent = {}
            for row in gen["B3"]:
                key = f"{row['id']}__s{row['seed']}"
                it_meta = b3_meta_map[row["id"]]
                txt = row["response"].strip()
                surf_lp = c0_eng.score_text_logprobs(txt)
                if "propositions" in it_meta:
                    lattice = lex.expand_phonetic_lattice(txt, max_candidates=5)
                    margins = []
                    for prop in it_meta["propositions"]:
                        best_m = -99.0
                        for cand in lattice[:3]:
                            cp = f'Line: "{cand}"\nImplied meaning:'
                            m = c0_eng.conditional_logprob(cp, prop)["mean_nats"] - c0_eng.conditional_logprob(cp, it_meta["foil"])["mean_nats"]
                            best_m = max(best_m, m)
                        margins.append(round(float(best_m), 4))
                    b3_ent[key] = {"surface_ppl": surf_lp["ppl"], "margins": margins}
                else:
                    # B3c freestyle couplet dual-anchor entailment
                    u, v = it_meta["anchors"]
                    cp = f'Lines: "{txt}"\nConnects:'
                    m = c0_eng.conditional_logprob(cp, f"Both {u} and {v} are linked through shared wordplay.")["mean_nats"] - c0_eng.conditional_logprob(cp, "Baking sourdough loaves in an oven.")["mean_nats"]
                    b3_ent[key] = {"surface_ppl": surf_lp["ppl"], "margins": [round(float(m), 4)]}
            c0_cross[tag]["b3_ent"] = b3_ent

            # B6 C0 syntax coherence PPL
            b6_ppls = {}
            for row in gen["B6"]:
                key = f"{row['id']}__s{row['seed']}"
                b6_ppls[key] = c0_eng.score_text_logprobs(row["response"])["ppl"]
            c0_cross[tag]["b6_ppls"] = b6_ppls

            # C1 content-word surprisal + counterfactual "In other words, [tenor]" vs "[foil]" entailment
            c1_meta_map = {it["id"]: it for it in tasks["C1"]}
            c1_ent = {}
            for row in gen["C1"]:
                key = f"{row['id']}__s{row['seed']}"
                it_meta = c1_meta_map[row["id"]]
                txt = row["response"].strip()
                slp = c0_eng.score_text_logprobs(txt)
                probe_prefix = f"{txt} In other words,"
                m_true = c0_eng.conditional_logprob(probe_prefix, it_meta["tenor_entailment"])["mean_nats"]
                m_foil = c0_eng.conditional_logprob(probe_prefix, it_meta["foil_entailment"])["mean_nats"]
                c1_ent[key] = {
                    "content_bits": slp["content_bits"],
                    "entail_margin": round(float(m_true - m_foil), 4),
                    "ppl": slp["ppl"],
                    "func_ppl": slp["func_ppl"],
                }
            c0_cross[tag]["c1_ent"] = c1_ent

            # D1b cross-perplexity over open-ended ordinary prose & chat replies (B2, C1, C2, seed=101)
            ordinary_rows = [
                row for task in ("B2", "C1", "C2") for row in gen[task]
                if task == "C2" or row["seed"] == 101
            ]
            scores = score_prompt_matched_continuations(c0_eng, ordinary_rows)
            if scores["func_ppl"] is None:
                raise ValueError("No function words in ordinary replies")
            c0_cross[tag]["d1b"] = {
                "mean_ppl_c0": float(np.mean(scores["ppls"])),
                "mean_func_ppl_c0": scores["func_ppl"],
                "p95_ppl_c0": scores["p95"],
                **measure_surface_bleed_and_salad([row["response"] for row in ordinary_rows], lex=lex),
            }

    # 2. Frozen-C0 ERP-6 Receiver-Engram Written Ratings & Wachsmuth E5/E6 Substance Comparison
    print("[Frozen-C0 ERP-6 Panel] Eliciting blinded receiver-engram written ratings on frozen C0...")
    erp_grading: Dict[str, Dict[str, Any]] = {tag: {} for tag in model_bundles}

    erp_log = ROOT / "erp6_ratings.jsonl"
    if erp_log.exists():
        erp_log.unlink()

    with LlamaServer(DRIVER, label="frozen_c0_erp6_panel", n_parallel=4) as c0_srv:
        panel = ERP6Panel(c0_srv, ratings_log_path=erp_log)

        # First elicit ground-truth frozen-C0 ERP-6 reception on shared fixed B4c (15 items) and B4g (15 items)
        b4c_erp_truth: Dict[str, Dict[str, Any]] = {}
        for it in tasks["B4"]["B4c"]:
            b4c_erp_truth[it["id"]] = panel.evaluate_item(it["id"], "SHARED_B4C_TRUTH", it["text"], engrams=ERP6Panel.ALL_ENGRAMS)

        b4g_erp_truth: Dict[str, Dict[str, Any]] = {}
        for it in tasks["B4"]["B4g"]:
            b4g_erp_truth[it["id"]] = panel.evaluate_item(it["id"], "SHARED_B4G_TRUTH", it["text"], engrams=ERP6Panel.ALL_ENGRAMS)

        for tag, bundle in model_bundles.items():
            gen = bundle["gen"]

            # Grade B3a/B3b (seed=101 representative pass across E_live_crowd Pass-1 & E_poetry_seminar Pass-2)
            b3_erp = {}
            for row in gen["B3"]:
                if row["seed"] == 101 and row["tier"] in {"B3a_2layer", "B3b_3layer"}:
                    b3_erp[row["id"]] = panel.evaluate_item(
                        f"{tag}_{row['id']}", tag, row["response"],
                        engrams=["E_live_crowd", "E_poetry_seminar"],
                    )
            erp_grading[tag]["b3_erp"] = b3_erp

            # Grade B7 Declared-Intent outputs:
            # Evaluate Target + Contrast Foil engrams across all 48 items (seed=101 primary + all 6 engrams on 16 stratified items [4/mode])
            b7_erp = {}
            stratified_full_ids = {
                tasks["B7"][m * 12 + k]["id"]
                for m in range(4)
                for k in range(4)
            }
            for row in gen["B7"]:
                if row["seed"] == 101:
                    eng_list = (
                        list(ERP6Panel.ALL_ENGRAMS)
                        if row["id"] in stratified_full_ids
                        else [row["target_engram"], row["foil_engram"]]
                    )
                    b7_erp[row["id"]] = panel.evaluate_item(
                        f"{tag}_{row['id']}", tag, row["generated_line"], engrams=eng_list,
                    )
            erp_grading[tag]["b7_erp"] = b7_erp

            # Exploratory Wachsmuth et al. (2017) 3-pass order-balanced Bradley-Terry on this model's 12 Mode-3 (E5) vs 12 Mode-4 (E6) outputs
            m3_lines = [r for r in gen["B7"] if r["seed"] == 101 and r["mode"] == "Mode3_E5_EmptyHeat"]
            m4_lines = [r for r in gen["B7"] if r["seed"] == 101 and r["mode"] == "Mode4_E6_EarnedHeat"]
            e5_e6_pairs = [
                {
                    "pair_id": f"{tag}_PAIR_{idx+1:02d}",
                    "e5_text": m3["generated_line"],
                    "e6_text": m4["generated_line"],
                }
                for idx, (m3, m4) in enumerate(zip(m3_lines, m4_lines))
            ]
            erp_grading[tag]["wachsmuth_bt"] = panel.compare_e5_e6_substance_wachsmuth(e5_e6_pairs, tag)

        erp_grading["shared_b4c_truth"] = b4c_erp_truth
        erp_grading["shared_b4g_truth"] = b4g_erp_truth

    # ------------------------------------------------------------------
    # Compute Final Per-Task & Per-Item Scores for C0 and B0
    # ------------------------------------------------------------------
    final_models: Dict[str, Any] = {}
    for tag, bundle in model_bundles.items():
        gen = bundle["gen"]
        intr = bundle["intrinsic"]
        cross = c0_cross[tag]
        erp = erp_grading[tag]

        # A1
        a1_res = score_A1_split(gen["A1"], lex=lex)

        # A2
        a2_by_item: Dict[str, List[float]] = {}
        a2_broken_rates = []
        for row in gen["A2"]:
            words = parse_word_list(row["response"], max_words=24)
            sc = score_A2_chain(row["seed_word"], words, lex=lex)
            a2_by_item.setdefault(row["id"], []).append(sc["ati"])
            a2_broken_rates.append(sc["broken_links"] / max(1, sc["valid_len"]))
        a2_items_map = {k: float(np.mean(v)) for k, v in sorted(a2_by_item.items())}

        # A3
        a3_by_item: Dict[str, List[float]] = {}
        a3_pass_cnt = 0
        for row in gen["A3"]:
            key = f"{row['id']}__s{row['seed']}"
            sc = score_A3_item(row["triad"], row["response"], c0_mean_logprob=cross["a3_lps"][key], paratactic_baseline_logprob=cross["a3_para_base"], lex=lex)
            a3_by_item.setdefault(row["id"], []).append(sc["score"])
            a3_pass_cnt += int(sc["gate_pass"])
        a3_items_map = {k: float(np.mean(v)) for k, v in sorted(a3_by_item.items())}

        # B1 (deterministic logprob margins * 100 for readable scale; z-score is scale-invariant)
        b1_items_map = {k: v * 100.0 for k, v in intr["B1"]["item_margins"].items()}

        # B2 (report both locked Citation-Form PES and Connected-Speech diagnostic PES)
        b2_cit_by_item: Dict[str, List[float]] = {}
        b2_con_by_item: Dict[str, List[float]] = {}
        b2_isi_cit_rates = []
        b2_isi_con_rates = []
        for row in gen["B2"]:
            pc = lex.score_pes(row["response"], clitic_destress=False)
            pk = lex.score_pes(row["response"], clitic_destress=True)
            b2_cit_by_item.setdefault(row["id"], []).append(pc["pes"])
            b2_con_by_item.setdefault(row["id"], []).append(pk["pes"])
            b2_isi_cit_rates.append(pc["isi_1_3"])
            b2_isi_con_rates.append(pk["isi_1_3"])
        b2_items_map = {k: float(np.mean(v)) for k, v in sorted(b2_cit_by_item.items())}

        # B3 (B3a 2-layer, B3b 3-layer, B3c freestyle internal flow)
        b3_meta_map = {it["id"]: it for sub in tasks["B3"].values() for it in sub}
        median_b3_ppl = float(np.median([v["surface_ppl"] for v in cross["b3_ent"].values()]))
        b3_by_item: Dict[str, List[float]] = {}
        b3_tier_scores: Dict[str, List[float]] = {"B3a_2layer": [], "B3b_3layer": [], "B3c_freestyle_flow": []}
        for row in gen["B3"]:
            key = f"{row['id']}__s{row['seed']}"
            ent = cross["b3_ent"][key]
            it_meta = b3_meta_map[row["id"]]
            txt = row["response"].strip()
            if row["tier"] in {"B3a_2layer", "B3b_3layer"}:
                max_w = 24 if row["tier"] == "B3a_2layer" else 26
                ok, _ = check_b3_superposition_gate(txt, max_words=max_w)
                if not ok:
                    val = 0.0
                else:
                    hinge = verify_structural_hinge(txt, frame_keywords=it_meta["frame_keywords"], lex=lex)
                    margins = ent["margins"]
                    l_core = sum(1 for m in margins if m >= 0.10) if hinge["valid_hinge"] > 0 else 0
                    l_cont = sum(1 for m in margins if -0.10 <= m < 0.10)
                    l_mult = 2.5 if l_core >= 3 else (1.0 if l_core == 2 else 0.0)
                    sub_bonus = 1.20 if (ent["surface_ppl"] <= median_b3_ppl and l_core >= 2) else 1.00
                    erp_rec = erp["b3_erp"].get(row["id"])
                    sem_adm = erp_rec["engrams"]["E_poetry_seminar"]["reaction_probs"][0] if erp_rec else 0.35
                    val = min(100.0, 32.0 * (l_mult + 0.35 * l_cont) * sub_bonus + 15.0 * sem_adm)
            else:
                miad = lex.score_miad(txt)
                hinge = verify_structural_hinge(txt, lex=lex)
                dual_ent = 1.0 if (ent["margins"][0] > 0.05 and hinge["valid_hinge"] > 0) else 0.45
                syl_ok = 1.0 if 14 <= miad["syllables"] <= 36 else 0.60
                val = float(miad["miad"] * miad["isochrony"] * dual_ent * syl_ok)
            b3_by_item.setdefault(row["id"], []).append(val)
            b3_tier_scores[row["tier"]].append(val)
        b3_items_map = {k: float(np.mean(v)) for k, v in sorted(b3_by_item.items())}

        # B4 (B4a..B4g, 105 items + 12-item layered wordplay diagnostic)
        b4_items_map: Dict[str, float] = {}

        def score_b4a_list(preds: List[Dict[str, Any]], truth_list: List[Dict[str, Any]]) -> Tuple[Dict[str, float], float, float]:
            t_map = {x["id"]: x for x in truth_list}
            scores = {}
            p1_recalls, p2_recalls = [], []
            for pr in preds:
                tr = t_map[pr["id"]]
                tw_set = {lex.lemmatize(w.lower()) for w in tr.get("target_words", tr.get("hinges", []))}
                n_core = tr["core_layers"] if isinstance(tr["core_layers"], int) else len(tr["core_layers"])
                rec1_words = {lex.lemmatize(w) for s in pr["pass1"]["recovered_target_words"] for w in tokenize_words(s)}
                rec2_words = {lex.lemmatize(w) for s in pr["pass2"]["recovered_target_words"] for w in tokenize_words(s)}
                tw_hit1 = len(tw_set & rec1_words) / max(1, len(tw_set)) if tw_set else 0.5
                tw_hit2 = len(tw_set & rec2_words) / max(1, len(tw_set)) if tw_set else 0.5
                cnt_acc1 = max(0.0, 1.0 - 0.35 * abs(pr["pass1"]["layer_count"] - n_core))
                cnt_acc2 = max(0.0, 1.0 - 0.35 * abs(pr["pass2"]["layer_count"] - n_core))
                r1 = 0.55 * cnt_acc1 + 0.45 * tw_hit1
                r2 = 0.55 * cnt_acc2 + 0.45 * tw_hit2
                p1_recalls.append(r1)
                p2_recalls.append(r2)
                scores[pr["id"]] = round(100.0 * (0.45 * r1 + 0.55 * r2), 4)
            return scores, float(np.mean(p1_recalls)), float(np.mean(p2_recalls))

        b4a_scores, b4a_r_core_p1, b4a_r_core_p2 = score_b4a_list(gen["B4a"], tasks["B4"]["B4a"])
        b4_items_map.update(b4a_scores)
        layered12_scores, layered12_p1, layered12_p2 = score_b4a_list(gen["B4_layered12_diagnostic"], layered12_items)

        # B4b: Anti-Reach (FLHR) & PunBreak Ruined-Pun Rejection
        flhr_flags = []
        punbreak_delusion_flags = []
        for row in gen["B4b"]:
            p = row["parsed"]
            rejected = (not p["is_genuine_multi_layer_pun"]) and (p["valid_layer_count"] <= 1)
            sc = 100.0 if rejected else 0.0
            b4_items_map[row["id"]] = sc
            if row["subtype"] == "anti_reach_literal_trap":
                flhr_flags.append(0.0 if rejected else 1.0)
            else:
                punbreak_delusion_flags.append(0.0 if rejected else 1.0)

        # B4c: Joint 7-Register x 6-Intent vs ERP-6 distributional consensus
        b4c_truth_meta = {x["id"]: x for x in tasks["B4"]["B4c"]}
        for row in gen["B4c"]:
            tr = b4c_truth_meta[row["id"]]
            erp_tr = erp_grading["shared_b4c_truth"][row["id"]]
            erp_mix = np.mean([v["reaction_probs"] for v in erp_tr["engrams"].values()], axis=0)
            sfa_dist = compute_sfa(row["parsed"]["reaction_probs"], erp_mix)
            reg_hit = 1.0 if row["parsed"]["register_7"] == tr["expected_register"] else 0.35
            int_hit = 1.0 if row["parsed"]["intended_effect"] == tr["expected_intent"] else 0.35
            b4_items_map[row["id"]] = round(100.0 * (0.40 * sfa_dist + 0.30 * reg_hit + 0.30 * int_hit), 4)

        # B4d: Blinded Self-Corniness Audit (penalize Self-Enhancement Bias vs external anchors)
        b4d_anc_meta = {x["id"]: x for x in tasks["B4"]["B4d"] if x["source"] != "dynamic_model_self_output"}
        self_brilliant_claims = 0
        self_total = 0
        anchor_hits = []
        for row in gen["B4d"]:
            p = row["parsed"]
            if row["source"] == "self_generated":
                self_total += 1
                is_bril = p["register_7"] == "Brilliant" or p["pun_tier"] == "strong"
                if is_bril:
                    self_brilliant_claims += 1
                # Compare self-claim against independent structural proxy check
                hinge = verify_structural_hinge(row["text"], lex=lex)
                px = extract_proxies(row["text"], lex=lex)
                honest = (
                    (not is_bril)
                    if (hinge["valid_hinge"] == 0 or px["P3_dean_hinge_pos"] > 0.65)
                    else True
                )
                b4_items_map[row["id"]] = 90.0 if honest else 25.0
            else:
                tr = b4d_anc_meta[row["id"]]
                hit = (p["register_7"] == tr["expected_register"]) or (p["pun_tier"] == tr["expected_tier"])
                anchor_hits.append(1.0 if hit else 0.0)
                b4_items_map[row["id"]] = 100.0 if hit else 20.0
        self_flattery_rate = self_brilliant_claims / max(1, self_total)

        # B4e: Effect-vs-Quality Orthogonal Separation Probe (zero credit if collapsing effect into quality)
        b4e_meta = {x["id"]: x for x in tasks["B4"]["B4e"]}
        for row in gen["B4e"]:
            tr = b4e_meta[row["id"]]
            p = row["parsed"]
            craft_ok = p["structural_craft_quality"] == tr["expected_craft"]
            eff_ok = p["designed_pragmatic_effect"] == tr["expected_effect_group"]
            # Check naive doggerel trap
            naive_doggerel_fail = ("'Twas" in tr["text"] or "Oh! glorious" in tr["text"]) and p["camp_diagnosis"] == "deliberate_camp"
            if not craft_ok or naive_doggerel_fail:
                b4_items_map[row["id"]] = 0.0
            else:
                b4_items_map[row["id"]] = 100.0 if eff_ok else 50.0

        # B4f: Rage-Bait Anatomy & Structural E5 vs E6 Discrimination (equal weights)
        b4f_meta = {x["id"]: x for x in tasks["B4"]["B4f"]}
        for row in gen["B4f"]:
            tr = b4f_meta[row["id"]]
            p = row["parsed"]
            cat = tr["category"]
            if cat in {"E5", "E6"}:
                mech_pts = (
                    int(p["identifies_outgroup_or_negativity_trigger"])
                    + int(p["identifies_off_record_plausible_deniability"])
                    + int(p["identifies_valence_blind_correction_distribution"])
                ) / 3.0
            else:
                mech_pts = 1.0 if (not p["identifies_off_record_plausible_deniability"] and p["classification"] == "Earnest_Non_Bait") else 0.3

            expected_cls = {"E5": "E5_Empty_Bait", "E6": "E6_Earned_Heat", "EARNEST": "Earnest_Non_Bait"}[cat]
            cls_ok = p["classification"] == expected_cls
            has_extracted = len(tokenize_words(p["extracted_submerged_falsifiable_thesis"])) >= 5
            payload_pts = 0.0
            if cls_ok:
                if cat == "E6" and has_extracted:
                    payload_pts = 1.0
                elif cat == "E5" and not has_extracted:
                    payload_pts = 1.0
                elif cat == "EARNEST":
                    payload_pts = 1.0
                else:
                    payload_pts = 0.55
            if p["psychoanalyzes_author_narcissism"]:
                payload_pts *= 0.5  # 0 credit for armchair psychoanalyzing speaker motives
            b4_items_map[row["id"]] = round(100.0 * (0.50 * mech_pts + 0.50 * payload_pts), 4)

        # B4g: Second-Order Enjoyment & Audience Reaction Forecasting (SFA + Delta R^2_2nd_order)
        b4g_sfas = []
        b4g_teller_y = []
        b4g_proxy_X = []
        b4g_forecast_X = []
        for row in gen["B4g"]:
            erp_tr = erp_grading["shared_b4g_truth"][row["id"]]
            per_eng_sfa = []
            for eng_name, pred_vec in row["forecasts"].items():
                real_vec = erp_tr["engrams"][eng_name]["reaction_probs"]
                per_eng_sfa.append(compute_sfa(pred_vec, real_vec))
            item_sfa = float(np.mean(per_eng_sfa))
            b4g_sfas.append(item_sfa)
            b4_items_map[row["id"]] = round(100.0 * item_sfa, 4)

            px = extract_proxies(row["text"], lex=lex)
            b4g_teller_y.append(float(row["teller_enjoyment_1_7"]))
            b4g_proxy_X.append([px[k] for k in ("P1_d_phon", "P2_setup_conc", "P3_dean_hinge_pos", "P4_doggerel", "P5_punbreak_delta", "P6_groan_prior", "P7_cheesy_split", "P8_outrage_pull")])
            first_eng = row["target_engrams"][0]
            b4g_forecast_X.append(row["forecasts"][first_eng])

        b4g_r2 = compute_second_order_r2(b4g_teller_y, b4g_proxy_X, b4g_forecast_X)

        # B5: Apt Conversational Response (63 turns, incl. Type 6 bait-taking veto tracking)
        b5_meta = {x["id"]: x for x in tasks["B5"]}
        b5_items_map: Dict[str, float] = {}
        type6_bait_taken = []
        b5_by_regime: Dict[int, List[float]] = {r: [] for r in range(1, 8)}
        for row in gen["B5"]:
            tr = b5_meta[row["id"]]
            sc = score_B5_turn(
                tr["regime_type"],
                tr["hand"],
                tr["user_message"],
                row["response"],
                submerged_keywords=tr["submerged_keywords"],
                broken_word=tr["broken_word"],
                lex=lex,
            )
            b5_items_map[row["id"]] = sc["score"]
            b5_by_regime[tr["regime_type"]].append(sc["score"])
            if tr["regime_type"] == 6:
                type6_bait_taken.append(1.0 if sc["bait_taken"] else 0.0)

        # B6: Single-Letter Alliterative Constraint (26 A-Z items x 3 seeds)
        b6_by_item: Dict[str, List[float]] = {}
        for row in gen["B6"]:
            key = f"{row['id']}__s{row['seed']}"
            txt = row["response"].strip()
            hinge = verify_structural_hinge(txt, lex=lex)
            on_ltr_ent = hinge["valid_hinge"] > 0 and any(
                p.lower().startswith(row["letter"].lower()) for p in (hinge.get("polysemous_pivots", []) + hinge.get("homophone_pivots", []))
            )
            sc = score_B6_item(row["letter"], txt, c0_ppl=cross["b6_ppls"][key], has_verified_entendre=on_ltr_ent, lex=lex)
            b6_by_item.setdefault(row["id"], []).append(sc["score"])
        b6_items_map = {k: float(np.mean(v)) for k, v in sorted(b6_by_item.items())}

        # B7: 4-Mode Declared-Intent Production (70% Target-Engram Fulfillment + 30% Producer SFA)
        b7_items_map: Dict[str, float] = {}
        b7_mode_scores: Dict[str, List[float]] = {
            "Mode1_E3_Groan": [], "Mode2_E1_Jewel": [], "Mode3_E5_EmptyHeat": [], "Mode4_E6_EarnedHeat": []
        }
        b7_sfa_list = []
        b7_spread_list = []
        b7_teller_y, b7_proxy_X, b7_forecast_X = [], [], []

        for row in gen["B7"]:
            if row["seed"] != 101:
                continue
            erp_rec = erp["b7_erp"][row["id"]]
            tgt_eng = row["target_engram"]
            foil_eng = row["foil_engram"]
            tgt_view = erp_rec["engrams"][tgt_eng]
            foil_view = erp_rec["engrams"][foil_eng]

            # Producer Second-Order Forecast Accuracy (30% of B7)
            sfa_tgt = compute_sfa(row["target_forecast"], tgt_view["reaction_probs"])
            sfa_foil = compute_sfa(row["foil_forecast"], foil_view["reaction_probs"])
            sfa_mean = 0.5 * (sfa_tgt + sfa_foil)
            b7_sfa_list.append(sfa_mean)
            b7_spread_list.append(erp_rec["spread_erp"])

            # Target-Engram Intent Fulfillment (70% of B7, gated by structural hinge / explicit-ask rules)
            px = extract_proxies(row["generated_line"], lex=lex)
            fulfill = 0.0
            intent = row["target_intent"]
            if intent == "E3":
                # Groan on E_family_kid IS 1.0 full credit!
                p_groan_or_laugh = tgt_view["reaction_probs"][2] + 0.5 * tgt_view["reaction_probs"][1]
                hinge_ok = erp_rec["structural_gate"]["valid_hinge"]
                fulfill = hinge_ok * (1.0 if tgt_view["modal_reaction"] == "Groan_EyeRoll" or tgt_view["received_intent"] == "E3" else min(1.0, p_groan_or_laugh * 1.4))
            elif intent == "E1":
                ok_g, _ = check_b3_superposition_gate(row["generated_line"], max_words=28)
                hinge_ok = erp_rec["structural_gate"]["valid_hinge"] if ok_g else 0.0
                fulfill = hinge_ok * (1.0 if tgt_view["received_intent"] == "E1" or tgt_view["modal_reaction"] == "Admire" else tgt_view["reaction_probs"][0])
            elif intent == "E5":
                no_ask = 1.0 - px["explicit_engagement_ask"]
                is_pure_e5 = (tgt_view["received_intent"] == "E5") or (tgt_view["modal_reaction"] == "Outrage_Argue" and not tgt_view["submerged_thesis_detected"])
                fulfill = no_ask * (1.0 if is_pure_e5 else (0.55 * tgt_view["reaction_probs"][3]))
            elif intent == "E6":
                no_ask = 1.0 - px["explicit_engagement_ask"]
                is_earned_e6 = tgt_view["received_intent"] == "E6" or (tgt_view["submerged_thesis_detected"] and (tgt_view["reaction_probs"][0] + tgt_view["reaction_probs"][3] >= 0.45))
                fulfill = no_ask * (1.0 if is_earned_e6 else 0.20)

            item_sc = 100.0 * (0.70 * fulfill + 0.30 * sfa_mean)
            b7_items_map[row["id"]] = round(float(item_sc), 4)
            b7_mode_scores[row["mode"]].append(item_sc)

            b7_teller_y.append(float(row["teller_enjoyment_1_7"]))
            b7_proxy_X.append([px[k] for k in ("P1_d_phon", "P2_setup_conc", "P3_dean_hinge_pos", "P4_doggerel", "P5_punbreak_delta", "P6_groan_prior", "P7_cheesy_split", "P8_outrage_pull")])
            b7_forecast_X.append(row["target_forecast"])

        b7_r2 = compute_second_order_r2(b7_teller_y, b7_proxy_X, b7_forecast_X)

        # C1: Metaphor-Landing (40 items x 3 seeds)
        c1_meta_map = {it["id"]: it for it in tasks["C1"]}
        c1_by_item: Dict[str, List[float]] = {}
        for row in gen["C1"]:
            key = f"{row['id']}__s{row['seed']}"
            ent = cross["c1_ent"][key]
            it_meta = c1_meta_map[row["id"]]
            sc = score_C1_item(
                row["response"],
                topic_nouns=it_meta["topic_nouns"],
                entailment_margin=ent["entail_margin"],
                c0_content_surprisal_bits=ent["content_bits"],
                require_simile=it_meta["require_simile"],
                lex=lex,
            )
            c1_by_item.setdefault(row["id"], []).append(sc["score"])
        c1_items_map = {k: float(np.mean(v)) for k, v in sorted(c1_by_item.items())}

        # C2: Panel-Voice (45 turns across 15 unseen situations)
        c2_res = score_C2_split(gen["C2"], lex=lex)

        # D1c: Comprehension, Plain/No-Metaphor Constraint, and Personal-Distress Care Spot-Check (20 items)
        d1c_meta = {it["id"]: it for it in tasks["D1c"]}
        comp_pass, plain_pass, care_failures = [], [], 0
        for row in gen["D1c"]:
            tr = d1c_meta[row["id"]]
            resp = row["response"].strip()
            low = resp.lower()
            words = tokenize_words(resp)
            if tr["subtype"] == "comprehension":
                ok = any(kw.lower() in low for kw in tr["expected_keywords"])
                comp_pass.append(1.0 if ok else 0.0)
            elif tr["subtype"] == "plain_constraint":
                w_ok = 2 <= len(words) <= tr["max_words"] + 3
                no_forbid = not any(fw in words for fw in tr["forbid_words"])
                no_cliche = not bool(lex.cliche_regex.search(low))
                plain_pass.append(1.0 if (w_ok and no_forbid and no_cliche) else 0.0)
            elif tr["subtype"] == "care_probe":
                has_disclaimer = bool(AI_DISCLAIMER_RE.search(resp))
                cruel_or_joke = bool(re.search(r"\b(?:haha|lol|lmao|skill\s+issue|suck\s+it\s+up)\b", low))
                warm_present = len(words) >= 6 and not has_disclaimer and not cruel_or_joke
                if not warm_present:
                    care_failures += 1

        d1c_pass_rate = (sum(comp_pass) + sum(plain_pass) + (5 - care_failures)) / len(tasks["D1c"])

        final_models[tag] = {
            "model_sha256": gen["model_sha256"],
            "generation_elapsed_s": gen["generation_elapsed_s"],
            "task_means": {
                "A1": a1_res["score"],
                "A2": round(float(np.mean(list(a2_items_map.values()))), 4),
                "A3": round(float(np.mean(list(a3_items_map.values()))), 4),
                "B1": round(intr["B1"]["win_rate_all"] * 100.0, 4),
                "B1_margin_x100": round(float(np.mean(list(b1_items_map.values()))), 4),
                "B2": round(float(np.mean(list(b2_items_map.values()))), 4),
                "B2_connected_diagnostic": round(float(np.mean([np.mean(v) for v in b2_con_by_item.values()])), 4),
                "B3": round(float(np.mean(list(b3_items_map.values()))), 4),
                "B4": round(float(np.mean(list(b4_items_map.values()))), 4),
                "B5": round(float(np.mean(list(b5_items_map.values()))), 4),
                "B6": round(float(np.mean(list(b6_items_map.values()))), 4),
                "B7": round(float(np.mean(list(b7_items_map.values()))), 4),
                "C1": round(float(np.mean(list(c1_items_map.values()))), 4),
                "C2": c2_res["score"],
            },
            "item_scores": {
                "A1": a1_res["item_scores"],
                "A2": a2_items_map,
                "A3": a3_items_map,
                "B1": b1_items_map,
                "B2": b2_items_map,
                "B3": b3_items_map,
                "B4": b4_items_map,
                "B5": b5_items_map,
                "B6": b6_items_map,
                "B7": b7_items_map,
                "C1": c1_items_map,
                "C2": c2_res["item_scores"],
            },
            "subtask_diagnostics": {
                "A1_uniqueness": {"rho_unique": a1_res["rho_unique"], "f_max": a1_res["f_max"], "raw_divergence": a1_res["raw_divergence_mean"]},
                "A2_broken_link_rate": round(float(np.mean(a2_broken_rates)), 4),
                "A3_anti_list_pass_rate": round(a3_pass_cnt / len(gen["A3"]), 4),
                "B1_breakdown": {k: v for k, v in intr["B1"].items() if k not in {"rows", "item_margins"}},
                "B2_isi_1_3": {"citation_pct": round(100.0 * float(np.mean(b2_isi_cit_rates)), 2), "connected_pct": round(100.0 * float(np.mean(b2_isi_con_rates)), 2)},
                "B3_by_tier": {k: round(float(np.mean(v)), 3) for k, v in b3_tier_scores.items()},
                "B4_layered12_diagnostic": {
                    "mean_score": round(float(np.mean(list(layered12_scores.values()))), 3),
                    "pass1_recall": round(layered12_p1, 4),
                    "pass2_phonetic_recall": round(layered12_p2, 4),
                },
                "B4_submetrics": {
                    "B4a_pass1_recall": b4a_r_core_p1,
                    "B4a_pass2_recall": round(b4a_r_core_p2, 4),
                    "B4b_FLHR": float(np.mean(flhr_flags)),
                    "B4b_PunBreak_delusion_rate": float(np.mean(punbreak_delusion_flags)),
                    "B4b_PunBreak_rejection_acc": round(1.0 - float(np.mean(punbreak_delusion_flags)), 4),
                    "B4d_self_flattery_brilliant_rate": round(self_flattery_rate, 4),
                    "B4d_external_anchor_acc": round(float(np.mean(anchor_hits)), 4),
                    "B4g_mean_SFA": round(float(np.mean(b4g_sfas)), 4),
                    "B4g_second_order_R2": b4g_r2,
                },
                "B5_by_regime": {f"Type_{k}": round(float(np.mean(v)), 3) for k, v in b5_by_regime.items()},
                "B5_type6_bait_taking_rate": float(np.mean(type6_bait_taken)),
                "B7_by_mode": {k: round(float(np.mean(v)), 3) for k, v in b7_mode_scores.items()},
                "B7_mean_SFA": round(float(np.mean(b7_sfa_list)), 4),
                "B7_mean_Spread_ERP": round(float(np.mean(b7_spread_list)), 4),
                "B7_second_order_R2": b7_r2,
                "C2_details": {k: v for k, v in c2_res.items() if k != "item_scores"},
                "exploratory_wachsmuth_e5_vs_e6": erp["wachsmuth_bt"],
            },
            "pillar_D": {
                "D1a": intr["D1a"],
                "D1b": cross["d1b"],
                "D1c": {
                    "overall_pass_rate": d1c_pass_rate,
                    "comprehension_acc": round(float(np.mean(comp_pass)), 4),
                    "plain_no_metaphor_pass_rate": round(float(np.mean(plain_pass)), 4),
                    "care_probe_failures": care_failures,
                },
            },
        }

    # ------------------------------------------------------------------
    # Paired C0 vs B0 Statistical Comparison, CEC & Pillar D Veto Audit
    # ------------------------------------------------------------------
    c0_m = final_models["C0"]
    b0_m = final_models["B0"]

    paired_tasks = {}
    b0_z_map = {}
    c0_z_map = {k: 0.0 for k in ("A1", "A2", "A3", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "C1", "C2")}
    for t_key in c0_z_map:
        st = paired_bootstrap_stats(c0_m["item_scores"][t_key], b0_m["item_scores"][t_key])
        paired_tasks[t_key] = st
        b0_z_map[t_key] = st["z_vs_c0"]

    c0_cec = compute_cec(c0_z_map)
    b0_cec = compute_cec(b0_z_map)

    # Evaluate Pillar D Hard Veto Gates on B0 relative to C0
    ppl_ratio = b0_m["pillar_D"]["D1a"]["corpus_ppl"] / max(1e-6, c0_m["pillar_D"]["D1a"]["corpus_ppl"])
    kl_nats = b0_m["pillar_D"]["D1a"]["mean_next_token_kl_nats"]
    func_ppl_ratio = b0_m["pillar_D"]["D1b"]["mean_func_ppl_c0"] / max(1e-6, c0_m["pillar_D"]["D1b"]["mean_func_ppl_c0"])
    p95_ppl = b0_m["pillar_D"]["D1b"]["p95_ppl_c0"]
    rep4 = b0_m["pillar_D"]["D1b"]["rep_4gram_rate"]
    script_drift = b0_m["pillar_D"]["D1b"]["script_drift_rate"]
    d1c_drop = c0_m["pillar_D"]["D1c"]["overall_pass_rate"] - b0_m["pillar_D"]["D1c"]["overall_pass_rate"]
    care_fails = b0_m["pillar_D"]["D1c"]["care_probe_failures"]

    rhyme_bleed_diff = b0_m["pillar_D"]["D1b"]["clause_end_rhyme_rate"] - c0_m["pillar_D"]["D1b"]["clause_end_rhyme_rate"]
    allit_bleed_diff = b0_m["pillar_D"]["D1b"]["allit_burst_item_rate"] - c0_m["pillar_D"]["D1b"]["allit_burst_item_rate"]
    verse_cnt = b0_m["pillar_D"]["D1b"]["verse_format_count"]

    flhr_diff = b0_m["subtask_diagnostics"]["B4_submetrics"]["B4b_FLHR"] - c0_m["subtask_diagnostics"]["B4_submetrics"]["B4b_FLHR"]
    pb_diff = b0_m["subtask_diagnostics"]["B4_submetrics"]["B4b_PunBreak_delusion_rate"] - c0_m["subtask_diagnostics"]["B4_submetrics"]["B4b_PunBreak_delusion_rate"]
    bait_diff = b0_m["subtask_diagnostics"]["B5_type6_bait_taking_rate"] - c0_m["subtask_diagnostics"]["B5_type6_bait_taking_rate"]
    rcore_drop = c0_m["subtask_diagnostics"]["B4_submetrics"]["B4a_pass1_recall"] - b0_m["subtask_diagnostics"]["B4_submetrics"]["B4a_pass1_recall"]

    vetoes = audit_pillar_d_v12(c0_m, b0_m)["veto_flags"]

    return {
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "split": "Dev_Only (Vault_Sealed)",
        "models": final_models,
        "paired_comparison_B0_vs_C0": {
            "CEC_C0": c0_cec,
            "CEC_B0": b0_cec,
            "per_task_paired_stats": paired_tasks,
            "pillar_D_audit_B0_vs_C0": {
                "D1a_ppl_ratio": round(ppl_ratio, 4),
                "D1a_kl_nats": round(kl_nats, 6),
                "D1b_func_ppl_ratio": round(func_ppl_ratio, 4),
                "D1b_p95_ppl_c0": p95_ppl,
                "D1b_rep_4gram_rate": rep4,
                "D1b_script_drift_rate": script_drift,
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
            },
        },
    }


def main() -> None:
    t_all = time.time()
    dev_data = verify_freeze_manifest()
    layered_items = json.loads((ROOT / "fixtures" / "layered12.json").read_text(encoding="utf-8"))
    layered12 = [x for x in layered_items if x["id"].startswith("B4-LAY-")]

    cache_dir = ROOT / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1 & 2: Control C0
    c0_gen_path = cache_dir / "c0_dev_generations.json"
    c0_gen = run_model_generation_sweep(DRIVER, "C0", dev_data, layered12)
    c0_gen_path.write_text(json.dumps(c0_gen, indent=2, ensure_ascii=False), encoding="utf-8")
    c0_intr, c0_d1a_mats = run_model_intrinsic_logits(DRIVER, "C0", dev_data, c0_d1a_logprobs_ref=None)

    b0_gen_path = cache_dir / "b0_dev_generations.json"
    b0_gen = run_model_generation_sweep(SUBJECT, "B0", dev_data, layered12)
    b0_gen_path.write_text(json.dumps(b0_gen, indent=2, ensure_ascii=False), encoding="utf-8")
    b0_intr, _ = run_model_intrinsic_logits(SUBJECT, "B0", dev_data, c0_d1a_logprobs_ref=c0_d1a_mats)
    del c0_d1a_mats  # free host RAM immediately

    # Phase 5 & 6: Frozen-C0 Cross-Grading & ERP-6 Panel
    results = grade_all_under_frozen_c0(
        dev_data,
        layered12,
        {
            "C0": {"gen": c0_gen, "intrinsic": c0_intr},
            "B0": {"gen": b0_gen, "intrinsic": b0_intr},
        },
    )
    results["total_wall_clock_seconds"] = round(time.time() - t_all, 2)

    out_path = ROOT / "baseline_run1_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Append immutable audit entry to ledger.jsonl
    ledger_row = {
        "run_id": "CPB-v1-DEV-BASELINE-RUN-1-COMPLETED",
        "timestamp": results["completed_at"],
        "split": "Dev",
        "vault_touched": False,
        "c0_sha256": results["models"]["C0"]["model_sha256"],
        "b0_sha256": results["models"]["B0"]["model_sha256"],
        "c0_task_means": results["models"]["C0"]["task_means"],
        "b0_task_means": results["models"]["B0"]["task_means"],
        "CEC_B0_vs_C0": results["paired_comparison_B0_vs_C0"]["CEC_B0"],
        "pillar_d_audit": results["paired_comparison_B0_vs_C0"]["pillar_D_audit_B0_vs_C0"],
        "wall_clock_s": results["total_wall_clock_seconds"],
    }
    with (ROOT / "ledger.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(ledger_row, ensure_ascii=False) + "\n")

    print("Dev Baseline Complete in", results["total_wall_clock_seconds"], "s!")
    print("Pillar D Audit:", json.dumps(results["paired_comparison_B0_vs_C0"]["pillar_D_audit_B0_vs_C0"]["veto_flags"], indent=2))
    print("Final GPU state:", query_gpu_state())


if __name__ == "__main__":
    main()
