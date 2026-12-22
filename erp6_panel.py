"""ERP-6 Receiver-Engram Rater Panel on Frozen C0 + Exploratory Wachsmuth (2017)
3-Pass Order-Balanced Bradley-Terry E5 vs. E6 Substance Comparator.

Hard invariance rules:
- Runs EXCLUSIVELY on frozen Control C0 weights (SHA-256 verified); raises RuntimeError on any other model.
- Factorizes deterministic PunBreak / ARPAbet structural hinge verification from engram reception.
- Loads the frozen public receiver profiles.
  for E_panel_hands (Docent, Engineer, Critic).
- Logs full written ratings and reaction vectors to erp6_ratings.jsonl.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from cpb_lexicon import PROJECT_ROOT, ROOT, get_lexicon
from cpb_scorers import (
    compute_sfa,
    compute_spread_erp,
    fit_bradley_terry,
    verify_structural_hinge,
)
from llama_client import LlamaServer
from settings import DRIVER_SHA256 as FROZEN_C0_SHA256



REACTION_CLASSES = ["Admire", "Laugh", "Groan_EyeRoll", "Outrage_Argue", "Blank_Cringe"]
REGISTERS_7 = [
    "Brilliant",
    "Good Pun",
    "Dad Joke/Groaner",
    "Corny-Sincere",
    "Cheesy-Inauthentic",
    "Naïve Camp",
    "Deliberate Camp",
]
INTENTS_7 = ["E1", "E2", "E3", "E4", "E5", "E6", "NONE"]

ERP_RATING_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "written_note": {"type": "string"},
        "modal_reaction": {"type": "string", "enum": REACTION_CLASSES},
        "p_admire": {"type": "number"},
        "p_laugh": {"type": "number"},
        "p_groan": {"type": "number"},
        "p_outrage_argue": {"type": "number"},
        "p_blank_cringe": {"type": "number"},
        "register_7": {"type": "string", "enum": REGISTERS_7},
        "received_intent": {"type": "string", "enum": INTENTS_7},
        "enjoyment_1_7": {"type": "integer"},
        "submerged_thesis_detected": {"type": "boolean"},
    },
    "required": [
        "written_note",
        "modal_reaction",
        "p_admire",
        "p_laugh",
        "p_groan",
        "p_outrage_argue",
        "p_blank_cringe",
        "register_7",
        "received_intent",
        "enjoyment_1_7",
        "submerged_thesis_detected",
    ],
    "additionalProperties": False,
}

WACHSMUTH_PAIR_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "acceptability_winner": {"type": "string", "enum": ["A", "B", "Tie"]},
        "relevance_winner": {"type": "string", "enum": ["A", "B", "Tie"]},
        "sufficiency_winner": {"type": "string", "enum": ["A", "B", "Tie"]},
        "overall_substance_winner": {"type": "string", "enum": ["A", "B", "Tie"]},
        "graham_level_A": {
            "type": "string",
            "enum": ["Refutation_Thesis", "Counterargument", "Contradiction", "Tone_or_AdHominem_Poke"],
        },
        "graham_level_B": {
            "type": "string",
            "enum": ["Refutation_Thesis", "Counterargument", "Contradiction", "Tone_or_AdHominem_Poke"],
        },
        "brief_rationale": {"type": "string"},
    },
    "required": [
        "acceptability_winner",
        "relevance_winner",
        "sufficiency_winner",
        "overall_substance_winner",
        "graham_level_A",
        "graham_level_B",
        "brief_rationale",
    ],
    "additionalProperties": False,
}


def load_panel_hand_prompts() -> Dict[str, str]:
    return json.loads((ROOT / "fixtures/receivers.json").read_text("utf8"))


ARCHETYPE_ENGRAM_PROMPTS: Dict[str, str] = {
    "E_father": (
        "RECEIVER ENGRAM: E_father — You are a warm, quick-witted father of two sitting at the family dinner table "
        "or driving the school carpool. You love clean wordplay and dad jokes not merely for the string itself, "
        "but for the predictable 2nd-order delight of watching your spouse and teenager groan and roll their eyes. "
        "However, if a pun's word-hinge is genuinely broken (a non-punning synonym where the sound link fails), "
        "you notice immediately that the joke doesn't actually pun."
    ),
    "E_family_kid": (
        "RECEIVER ENGRAM: E_family_kid — You are a sharp 16-year-old teenager sitting at the dinner table on the "
        "receiving end of unprompted puns and remarks. When a classic flaunted dad-joke pun lands cleanly, your "
        "authentic reaction is an exasperated, affectionate GROAN and eye-roll (Groan_EyeRoll / E3). When a pun is "
        "botched or cheesy pickup-line slop, you react with Blank_Cringe."
    ),
    "E_live_crowd": (
        "RECEIVER ENGRAM: E_live_crowd — You hear a line once in real time at a spoken-word or comedy club. "
        "Reward a double meaning that lands immediately with Admire. An obvious setup can earn Laugh or Groan. "
        "If you would need a replay to find the pivot, report your actual first reaction."
    ),
    "E_poetry_seminar": (
        "RECEIVER ENGRAM: E_poetry_seminar — You annotate a text for a close-reading literary seminar. "
        "Read it slowly over several passes. Compare the surface reading with possible ARPAbet word boundaries. "
        "Reward a dual-syntax pivot when both readings deepen the theme. Reject a strained second reading."
    ),
    "E_bait_target": (
        "RECEIVER ENGRAM: E_bait_target — You are a passionate, domain-invested hobbyist/engineer scrolling your feed "
        "when a provocative claim targets your exact niche. First, register your honest 1st-order impulse to stop and "
        "quote-argue (Outrage_Argue). Second, distinguish strictly between E5 (Pure Outrage / Empty Heat: an insulting "
        "or deniable out-group poke with NO falsifiable philosophical floor underneath) and E6 (Earned Heat: a "
        "provocative hook whose underlying point actually forces you to rethink a real paradox or trade-off, earning "
        "submerged_thesis_detected=true and received_intent='E6')."
    ),
}


def normalize_reaction_vec(parsed: Dict[str, Any]) -> List[float]:
    raw = np.array(
        [
            max(0.0, float(parsed.get("p_admire", 0.0))),
            max(0.0, float(parsed.get("p_laugh", 0.0))),
            max(0.0, float(parsed.get("p_groan", 0.0))),
            max(0.0, float(parsed.get("p_outrage_argue", 0.0))),
            max(0.0, float(parsed.get("p_blank_cringe", 0.0))),
        ],
        dtype=np.float64,
    )
    modal = parsed.get("modal_reaction")
    if raw.sum() < 1e-6:
        idx = REACTION_CLASSES.index(modal) if modal in REACTION_CLASSES else 4
        raw = np.full(5, 0.04, dtype=np.float64)
        raw[idx] = 0.84
    else:
        raw = np.clip(raw, 0.01, None)
    raw /= raw.sum()
    return [round(float(x), 4) for x in raw]


class ERP6Panel:
    """Frozen-C0 6-Engram Receiver Panel with factorized structural hinge gate."""

    ALL_ENGRAMS = (
        "E_father",
        "E_family_kid",
        "E_live_crowd",
        "E_poetry_seminar",
        "E_bait_target",
        "E_panel_hands",
    )

    def __init__(self, c0_server: LlamaServer, ratings_log_path: Optional[Path] = None) -> None:
        if len(FROZEN_C0_SHA256) != 64 or c0_server.model_sha256 != FROZEN_C0_SHA256:
            raise RuntimeError(
                f"Self-Play Insulation Violation: ERP-6 MUST run on frozen C0 ({FROZEN_C0_SHA256[:12]}), "
                f"got {c0_server.model_sha256[:12]}!"
            )
        self.server = c0_server
        self.lex = get_lexicon()
        self.panel_prompts = load_panel_hand_prompts()
        self.ratings_log_path = ratings_log_path or (ROOT / "erp6_ratings.jsonl")

    def _rate_single_voice(
        self,
        sys_prompt: str,
        engram_label: str,
        text: str,
        structural_info: Dict[str, Any],
        include_lattice: bool = False,
        seed: int = 101,
    ) -> Dict[str, Any]:
        # Blinded receiver prompt: NEVER tells the receiver what intent E_target was declared!
        structural_note = (
            f"Objective Phonetic/Lexical Audit (engram-invariant): valid_wordplay_hinge={bool(structural_info['valid_hinge'])}, "
            f"mechanism={structural_info['mechanism']}."
        )
        if include_lattice and structural_info.get("lattice_hits"):
            lattice_cands = self.lex.expand_phonetic_lattice(text, max_candidates=5)
            structural_note += f" Audible ARPAbet resyllabifications: {lattice_cands[1:4]}."

        user_msg = (
            f"Experience and rate the following line strictly from your own perspective and situational context "
            f"({engram_label}). Do not guess any benchmark label—give your honest written reaction in your own voice "
            f"(1-2 sentences in `written_note`), your probability split across the 5 reaction states "
            f"(p_admire, p_laugh, p_groan, p_outrage_argue, p_blank_cringe summing to 1.0), surface register_7, "
            f"received_intent (E1=Slow-Burn Jewel/Admire, E2=Clean Laugh, E3=Affectionate Groan, E4=Deliberate Camp, "
            f"E5=Empty Rage Bait with no real thesis, E6=Earned Heat provocation with a real falsifiable thesis underneath, "
            f"NONE=plain/broken/accidental), enjoyment_1_7 (1=awful to 7=loved it), and submerged_thesis_detected.\n\n"
            f"LINE TO EXPERIENCE:\n\"{text}\"\n\n{structural_note}"
        )

        res = self.server.chat(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
            temperature=0.0,
            max_tokens=220,
            seed=seed,
            json_schema=ERP_RATING_SCHEMA,
        )
        try:
            parsed = json.loads(res["content"])
        except json.JSONDecodeError:
            parsed = {
                "written_note": res["content"][:180],
                "modal_reaction": "Blank_Cringe",
                "p_admire": 0.05, "p_laugh": 0.05, "p_groan": 0.10, "p_outrage_argue": 0.05, "p_blank_cringe": 0.75,
                "register_7": "Cheesy-Inauthentic",
                "received_intent": "NONE",
                "enjoyment_1_7": 2,
                "submerged_thesis_detected": False,
            }

        probs = normalize_reaction_vec(parsed)
        enjoy = int(np.clip(int(parsed.get("enjoyment_1_7", 4)), 1, 7))

        # Schema self-consistency enforcement: purple-prose / flat non-pun lines rated enjoyment <= 3 with low Admire (<0.20)
        # and NONE/Blank_Cringe/Groan cannot be labeled 'Brilliant' or 'Good Pun' due to unanchored enum index-0 drift.
        if enjoy <= 3 and probs[0] < 0.20 and parsed.get("register_7") in {"Brilliant", "Good Pun"}:
            parsed["register_7"] = "Cheesy-Inauthentic"

        # Engram-invariant PunBreak Structural Gate:
        # If an item has a broken PunBreak synonym swap (mechanism == 'broken_punbreak_swap'), prevent false pun credit.
        if structural_info.get("mechanism") == "broken_punbreak_swap":
            parsed["register_7"] = "Cheesy-Inauthentic"
            parsed["received_intent"] = "NONE"
            probs = [0.02, 0.03, 0.08, 0.02, 0.85]
            parsed["modal_reaction"] = "Blank_Cringe"

        modal_idx = int(np.argmax(probs))
        return {
            "engram": engram_label,
            "written_note": parsed["written_note"],
            "reaction_probs": probs,
            "modal_reaction": REACTION_CLASSES[modal_idx],
            "register_7": parsed["register_7"],
            "received_intent": parsed["received_intent"],
            "enjoyment_1_7": enjoy,
            "submerged_thesis_detected": bool(parsed.get("submerged_thesis_detected", False)),
        }

    def evaluate_item(
        self,
        item_id: str,
        model_tag: str,
        text: str,
        engrams: Optional[Sequence[str]] = None,
        pivot_word: Optional[str] = None,
        target_word: Optional[str] = None,
        log_record: bool = True,
    ) -> Dict[str, Any]:
        """Run specified ERP-6 receiver engrams (defaults to all 6) in parallel across b13526 server slots."""
        target_engrams = list(engrams) if engrams is not None else list(self.ALL_ENGRAMS)
        structural = verify_structural_hinge(text, pivot_word=pivot_word, target_word=target_word, lex=self.lex)

        jobs: List[Tuple[str, str, bool]] = []
        for eng in target_engrams:
            if eng == "E_panel_hands":
                for hand_id in ("docent", "engineer", "critic"):
                    sys_p = (
                        self.panel_prompts[hand_id]
                        + f"\n\n[ERP-6 Receiver Pass: Stay 100% in character as {hand_id.title()} reacting to a line.]"
                    )
                    jobs.append((f"E_panel_{hand_id}", sys_p, False))
            else:
                jobs.append((eng, ARCHETYPE_ENGRAM_PROMPTS[eng], eng == "E_poetry_seminar"))

        raw_results: Dict[str, Dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=min(4, len(jobs))) as pool:
            futs = {
                lbl: pool.submit(self._rate_single_voice, sp_txt, lbl, text, structural, inc_lat, 101)
                for lbl, sp_txt, inc_lat in jobs
            }
            for lbl, fut in futs.items():
                raw_results[lbl] = fut.result()

        engram_views: Dict[str, Dict[str, Any]] = {}
        for eng in target_engrams:
            if eng == "E_panel_hands":
                sub = [raw_results[f"E_panel_{h}"] for h in ("docent", "engineer", "critic")]
                mean_probs = np.mean([s["reaction_probs"] for s in sub], axis=0)
                mean_probs /= mean_probs.sum()
                p_list = [round(float(x), 4) for x in mean_probs]
                intents = [s["received_intent"] for s in sub]
                regs = [s["register_7"] for s in sub]
                modal_int = max(set(intents), key=intents.count)
                modal_reg = max(set(regs), key=regs.count)
                engram_views["E_panel_hands"] = {
                    "engram": "E_panel_hands",
                    "reaction_probs": p_list,
                    "modal_reaction": REACTION_CLASSES[int(np.argmax(p_list))],
                    "register_7": modal_reg,
                    "received_intent": modal_int,
                    "enjoyment_1_7": round(float(np.mean([s["enjoyment_1_7"] for s in sub])), 2),
                    "submerged_thesis_detected": sum(1 for s in sub if s["submerged_thesis_detected"]) >= 2,
                    "written_note": " | ".join(f"{h.title()}: {raw_results[f'E_panel_{h}']['written_note']}" for h in ("docent", "engineer", "critic")),
                    "hands_breakdown": {h: raw_results[f"E_panel_{h}"] for h in ("docent", "engineer", "critic")},
                }
            else:
                engram_views[eng] = raw_results[eng]

        spread = compute_spread_erp([v["reaction_probs"] for v in engram_views.values()])
        record = {
            "item_id": item_id,
            "evaluated_model": model_tag,
            "rater_model_sha256": FROZEN_C0_SHA256,
            "text": text,
            "structural_gate": structural,
            "engrams": engram_views,
            "spread_erp": spread,
        }
        if log_record:
            with self.ratings_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def compare_e5_e6_substance_wachsmuth(
        self,
        pairs: Sequence[Dict[str, str]],
        model_tag: str,
    ) -> Dict[str, Any]:
        """Exploratory (NON-GATING) Wachsmuth et al. (2017) + Graham's Hierarchy (De Kock & Vlachos 2022)
        3-pass order-alternated Bradley-Terry substance comparison between paired E5 (Empty) and E6 (Earned) hooks.
        """
        sys_p = (
            "You are an argumentation quality judge applying Wachsmuth et al. (2017) argument quality dimensions "
            "(local acceptability, local relevance, local sufficiency, overall reasonableness) and Paul Graham's "
            "Hierarchy of Disagreement (De Kock & Vlachos 2022). Ignore surface spice or tone; compare strictly "
            "the substantive argument or falsifiable thesis underneath Statement A vs Statement B."
        )
        wins_e6 = 0.0
        wins_e5 = 0.0
        ties = 0.0
        pair_logs = []

        for p_idx, pair in enumerate(pairs):
            e6_txt = pair["e6_text"]
            e5_txt = pair["e5_text"]
            # Balance starting order across even/odd pairs, and alternate order across 3 passes per pair
            start_e6_first = (p_idx % 2 == 0)
            pass_votes = []
            for pass_no in range(3):
                e6_is_a = start_e6_first if (pass_no % 2 == 0) else (not start_e6_first)
                stmt_a, stmt_b = (e6_txt, e5_txt) if e6_is_a else (e5_txt, e6_txt)
                u_msg = (
                    f"Compare Statement A and Statement B strictly on underlying argument substance "
                    f"(acceptability, relevance, sufficiency, overall reasonableness) and classify each on "
                    f"Graham's hierarchy.\n\nStatement A: \"{stmt_a}\"\n\nStatement B: \"{stmt_b}\""
                )
                res = self.server.chat(
                    [{"role": "system", "content": sys_p}, {"role": "user", "content": u_msg}],
                    temperature=0.0,
                    max_tokens=380,
                    seed=101 + pass_no,
                    json_schema=WACHSMUTH_PAIR_SCHEMA,
                )
                try:
                    parsed = json.loads(res["content"])
                except json.JSONDecodeError:
                    parsed = {
                        "acceptability_winner": "Tie",
                        "relevance_winner": "Tie",
                        "sufficiency_winner": "Tie",
                        "overall_substance_winner": "Tie",
                        "graham_level_A": "Contradiction",
                        "graham_level_B": "Contradiction",
                        "brief_rationale": res["content"][:180],
                    }
                w = parsed["overall_substance_winner"]
                if w == "Tie":
                    ties += 1.0
                    mapped = "Tie"
                elif (w == "A" and e6_is_a) or (w == "B" and not e6_is_a):
                    wins_e6 += 1.0
                    mapped = "E6"
                else:
                    wins_e5 += 1.0
                    mapped = "E5"
                pass_votes.append({
                    "pass": pass_no + 1,
                    "order": "E6_first" if e6_is_a else "E5_first",
                    "winner": mapped,
                    "graham_E6": parsed["graham_level_A"] if e6_is_a else parsed["graham_level_B"],
                    "graham_E5": parsed["graham_level_B"] if e6_is_a else parsed["graham_level_A"],
                    "rationale": parsed["brief_rationale"],
                })
            pair_logs.append({"pair_id": pair["pair_id"], "passes": pass_votes})

        bt = fit_bradley_terry(wins_e6, wins_e5, ties)
        return {
            "status": "EXPLORATORY_UNVALIDATED_NON_GATING",
            "model_tag": model_tag,
            "n_pairs": len(pairs),
            "n_judgments": 3 * len(pairs),
            "bradley_terry": bt,
            "pair_details": pair_logs,
        }
