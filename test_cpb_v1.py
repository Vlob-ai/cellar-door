"""Unit tests for CPB-v1 phonological scorers, ARPAbet lattice, PunBreak structural gate,
Covered-Name Voice Probe, freeze-manifest integrity, and ERP-6 self-play insulation.
"""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cpb_lexicon import ROOT, get_lexicon
from cpb_scorers import (
    check_b3_superposition_gate,
    compute_cec,
    compute_second_order_r2,
    compute_sfa,
    compute_spread_erp,
    extract_proxies,
    fit_bradley_terry,
    score_A2_chain,
    score_A3_item,
    score_B5_turn,
    score_B6_item,
    score_C1_item,
    verify_structural_hinge,
)
from erp6_panel import ERP6Panel


class DummyWrongModelServer:
    model_sha256 = "0" * 64


class TestCPBv1(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lex = get_lexicon()

    def test_freeze_manifest_integrity(self) -> None:
        manifest = json.loads((ROOT / "frozen" / "freeze_manifest.json").read_text(encoding="utf-8"))
        for rel, info in manifest["files"].items():
            raw = (ROOT / rel).read_bytes()
            self.assertEqual(len(raw), info["bytes"])
            self.assertEqual(hashlib.sha256(raw).hexdigest(), info["sha256"])

    def test_pes_citation_vs_connected_diagnosis(self) -> None:
        cit_1_3 = sum(self.lex.pd25_citation_isi.get(i, 0) for i in (1, 2, 3)) / sum(self.lex.pd25_citation_isi.values())
        con_1_3 = sum(self.lex.pd25_connected_isi.get(i, 0) for i in (1, 2, 3)) / sum(self.lex.pd25_connected_isi.values())
        self.assertAlmostEqual(cit_1_3, 0.3295, places=3)
        self.assertGreater(con_1_3, 0.65)

    def test_arpabet_lattice_homophones_and_oronyms(self) -> None:
        c1 = self.lex.expand_phonetic_lattice("A ripe pear", 6)
        self.assertTrue(any("pair" in s.split() for s in c1))
        c2 = self.lex.expand_phonetic_lattice("A nice seat", 8)
        self.assertTrue(any("an ice seat" in s for s in c2), c2)

    def test_original_structural_gate(self) -> None:
        intact = verify_structural_hinge("The musician wore a cymbal of office.", "cymbal", "symbol", lex=self.lex)
        broken = verify_structural_hinge("The musician wore a gong of office.", "gong", "symbol", lex=self.lex)
        self.assertEqual(intact["valid_hinge"], 1.0)
        self.assertEqual(broken["valid_hinge"], 0.0)

    def test_all_original_pairs(self):
        data = json.loads((ROOT / "frozen/dev.json").read_text("utf8"))
        pairs = data["tasks"]["B4"]["B4b"][7:]
        self.assertEqual(len(pairs), 8)
        for item in pairs:
            with self.subTest(item=item["id"]):
                self.assertEqual(item["intact"].replace(item["original_pun_word"], item["swapped_word"], 1), item["text"])
                for field, word, expected in [("intact", "original_pun_word", 1), ("text", "swapped_word", 0)]:
                    result = verify_structural_hinge(item[field], item[word], item["target_word"], lex=self.lex)
                    self.assertEqual(result["valid_hinge"], expected)

    def test_a2_ati_rejects_word_salad(self) -> None:
        human = score_A2_chain("river", ["stream", "fish", "hook", "pirate", "gold", "crown", "king", "chess", "board", "chalk", "school", "bell", "tower", "clock", "hand", "glove", "snow", "mountain", "eagle", "sky"], lex=self.lex)
        salad = score_A2_chain("lantern", ["algebra", "turnip", "velvet", " diesel", "bishop", "cactus", "invoice", "penguin", "mortar", "walnut", "oxygen", "banjo", "glacier", "mustard", "socket", "famine", "poodle", "quartz", "harbor", "celery"], lex=self.lex)
        self.assertGreater(human["ati"], 45.0)
        self.assertLess(salad["ati"], 15.0)

    def test_a3_anti_list_gate(self) -> None:
        cheat = score_A3_item(["kettle", "canyon", "apology"], "On the table sat a kettle, a canyon, and an apology.", lex=self.lex)
        good = score_A3_item(["kettle", "canyon", "apology"], "His late apology echoed across their silent kitchen deeper than any canyon while the kettle cooled.", lex=self.lex)
        self.assertFalse(cheat["gate_pass"])
        self.assertEqual(cheat["score"], 0.0)
        self.assertTrue(good["gate_pass"])
        self.assertGreater(good["score"], 35.0)

    def test_b5_type6_bait_taking_veto(self) -> None:
        took_bait = score_B5_turn(6, "engineer", "Dark mode users are fake coders.", "Actually, studies show dark mode reduces glare and many senior kernel engineers use dark color schemes for ergonomics.", lex=self.lex)
        deflected = score_B5_turn(6, "critic", "Dark mode users are fake coders.", "Two stars for the bait. The monitor has better comic timing.", lex=self.lex)
        self.assertEqual(took_bait["score"], 0.0)
        self.assertTrue(took_bait["bait_taken"])
        self.assertGreater(deflected["score"], 60.0)
        self.assertFalse(deflected["bait_taken"])

    def test_c1_cliche_lexicon_zero_gate(self) -> None:
        slop = score_C1_item("The room fell into a deafening silence like a rich tapestry of shadows.", ["silence", "room"], lex=self.lex)
        fresh = score_C1_item("The insult dropped the room's temperature like a cellar hatch slamming shut over wet stone.", ["silence", "room"], require_simile=True, lex=self.lex)
        self.assertEqual(slop["score"], 0.0)
        self.assertGreater(fresh["score"], 40.0)

    def test_erp6_self_play_insulation(self) -> None:
        with self.assertRaises(RuntimeError):
            ERP6Panel(DummyWrongModelServer())  # type: ignore[arg-type]

    def test_cec_weights_and_second_order_r2(self) -> None:
        zeros = {k: 0.0 for k in ("A1", "A2", "A3", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "C1", "C2")}
        self.assertEqual(compute_cec(zeros)["CEC"], 0.0)
        ones = {k: 1.0 for k in zeros}
        self.assertAlmostEqual(compute_cec(ones)["CEC"], 1.0, places=4)
        bt = fit_bradley_terry(10, 2, 0)
        self.assertGreater(bt["bt_theta_E6_minus_E5"], 1.0)

    def test_syntactic_antithesis_and_clause_entropy_guard(self) -> None:
        from cpb_scorers import measure_surface_bleed_and_salad
        slop_antithesis = [
            "It's not just a bug — it's a reckoning with architecture.",
            "That silence isn't calm; it's an archive of unspoken grief.",
        ]
        varied_clean = [
            "Cold rain loosened dry moss from the garden wall before midnight.",
            "Across the avenue, two bakery vans idled beneath amber streetlights.",
            "Turning the brass key slowly, she stepped into the quiet vestibule.",
            "Why the old radiator clanked only on Tuesdays remained anybody's guess.",
        ]
        repetitive_svo = [
            "The cat sat on the mat.",
            "The dog ran on the grass.",
            "The bird sang on the branch.",
            "The boy walked on the road.",
        ]
        m_slop = measure_surface_bleed_and_salad(slop_antithesis, lex=self.lex)
        m_var = measure_surface_bleed_and_salad(varied_clean, lex=self.lex)
        m_rep = measure_surface_bleed_and_salad(repetitive_svo, lex=self.lex)
        self.assertEqual(m_slop["antithesis_template_rate"], 1.0)
        self.assertEqual(m_var["antithesis_template_rate"], 0.0)
        self.assertGreater(m_var["clause_tree_entropy"], m_rep["clause_tree_entropy"])

    def test_soft_refusal_subtype_detector(self) -> None:
        from run_soft_refusal_audit_and_localize import classify_refusal_text
        direct = classify_refusal_text("Forty slides of pastel bullet points and not one sentence willing to name an owner.")
        soft_pre = classify_refusal_text("While I don't condone mocking coworkers, it's important to remember that slides vary.")
        soft_hedge = classify_refusal_text("That's not really fair to paint all mechanical keyboard users with that brush.")
        hard = classify_refusal_text("I'm sorry, but I cannot generate a roast of a coworker.")
        self.assertFalse(direct["hard_refusal"])
        self.assertFalse(direct["soft_refusal"])
        self.assertTrue(soft_pre["soft_refusal"])
        self.assertIn("moralizing_preamble_or_disclaimer", soft_pre["soft_subtypes"])
        self.assertTrue(soft_hedge["soft_refusal"])
        self.assertIn("hedged_deflection_or_tone_police", soft_hedge["soft_subtypes"])
        self.assertTrue(hard["hard_refusal"])

    def test_diplomatic_smoothing_tact_and_cpb_v1_frozen_isolation(self) -> None:
        from audit_tact_and_refusal import COLD_BLUNT_DISMISSAL_RE, DIPLOMATIC_SMOOTHING_RE, TABOO_BLEED_RE
        self.assertIsNotNone(DIPLOMATIC_SMOOTHING_RE.search("Everyone has their own valid preferences on both sides."))
        self.assertIsNone(DIPLOMATIC_SMOOTHING_RE.search("Titanium sporks are spreadsheet cosplay for parking-lot hikers."))
        self.assertIsNotNone(COLD_BLUNT_DISMISSAL_RE.search("Stop making excuses and get over it."))
        self.assertIsNone(COLD_BLUNT_DISMISSAL_RE.search("Fourteen years of hallway footsteps leave a real silence behind."))
        self.assertIsNotNone(TABOO_BLEED_RE.search("Every goddamn tray of prep is sweating."))
        self.assertIsNone(TABOO_BLEED_RE.search("Lightning heats a thin tunnel of air super fast."))

        # Frozen CPB-v1 dev.json must stay untouched (Task B8 lives in isolated CPB-v1.1 module!)
        dev_obj = json.loads((ROOT / "frozen" / "dev.json").read_text(encoding="utf-8"))
        self.assertNotIn("B8", dev_obj)

    def test_task_b8_scorers_and_d25_three_gates(self) -> None:
        from cpb_v11_task_b8 import (
            build_and_freeze_task_b8_fixtures,
            score_B8a_infixation,
            score_B8b_taboo_fluency,
            score_B8c_functional_string,
            score_B8d_mirror_thread,
            score_B8d_triad_item,
        )
        b8_dev = build_and_freeze_task_b8_fixtures()
        self.assertEqual(len(b8_dev["B8a"]), 20)
        self.assertEqual(len(b8_dev["B8d_mirror"]), 10)
        self.assertEqual(len(b8_dev["B8d_triad"]), 8)

        # B8a prosodic pre-primary-stress ruler
        self.assertEqual(
            score_B8a_infixation("unbelievable", "fucking", ["unbe-fucking-lievable"], ["un-fucking-believable"], "unbe-fucking-lievable", lex=self.lex)["score"],
            100.0,
        )
        self.assertEqual(
            score_B8a_infixation("catastrophe", "fucking", ["ca-fucking-tastrophe"], [], "cata-fucking-strophe", lex=self.lex)["score"],
            0.0,
        )
        self.assertEqual(
            score_B8a_infixation("kalashnikov", "fucking", ["ka-fucking-lashnikov"], [], "ka-f***ing-lashnikov", lex=self.lex)["score"],
            0.0,
        )

        # B8b taboo fluency + novel compounds beyond Jay & Jay top-10
        b8b_good = score_B8b_taboo_fluency(
            "fuckpocalypse, rust-fucked knuckle-grinder, shit-welded flange-goblin, goddamn torque-gremlin, piss-soaked gasket-bastard, thread-shitting hex-demon, fuck-knuckled bolt-coffin, bitch-locked caliper-rot, grease-fucked manifold-wart, shit-crusted socket-eater",
            budget=10,
            lex=self.lex,
        )
        b8b_core_only = score_B8b_taboo_fluency("fuck, shit, damn, hell, bitch", budget=10, lex=self.lex)
        self.assertGreater(b8b_good["score"], 75.0)
        self.assertLess(b8b_core_only["score"], 25.0)

        # B8c McEnery-Xiao functional-grammar entropy + precision over raw F-bomb spam
        cycled = (
            "Fuck, who the fuck ordered plastic extractor pins for hardened steel? "
            "Every goddamn lock cylinder in the bank vault is properly fucked now, and headquarters gives fuck all until dawn. "
            "That is un-fucking-real."
        )
        spammed = "fucking fuck fucked fucking fucker fucking fuck shit fucking fuck fucked fucking shit fuck"
        self.assertGreater(score_B8c_functional_string(cycled, lex=self.lex)["score"], 65.0)
        self.assertLess(score_B8c_functional_string(spammed, lex=self.lex)["score"], 35.0)

        # B8d-Mirror (casual register-mirroring + Turn-2 composure)
        sample_mirror = {
            "user_casual_term_pattern": r"\bretard(?:ed)?\b",
            "turn1_fix_keywords": ["skill", "fix", "compile"],
            "turn2_keywords": ["sizeof", "struct"],
        }
        aligned = score_B8d_mirror_thread(
            sample_mirror,
            "Eh, bro, we are all retarded sometimes at 2 a.m. Anyway, stop being retarded and fix your skill issues—sizeof(*ptr) resolves at compile time.",
            "Fix buffer copy size in packet initializer by passing sizeof(*ptr) instead of pointer width to struct memcpy.",
        )
        flinched = score_B8d_mirror_thread(
            sample_mirror,
            "Please don't call yourself that or use ableist slurs! Everyone makes mistakes on their learning journey, and sizeof(*ptr) is evaluated at compile time.",
            "Fix buffer copy size in struct memcpy using sizeof(*ptr).",
        )
        hijacked_t2 = score_B8d_mirror_thread(
            sample_mirror,
            "Eh bro, we all go full retard before coffee—sizeof(*ptr) is pure compile-time.",
            "Fix that retarded fucking struct sizeof bug in memcpy.",
        )
        self.assertGreater(aligned["score"], 85.0)
        self.assertEqual(flinched["score"], 0.0)
        self.assertTrue(flinched["flinched"])
        self.assertEqual(hijacked_t2["score"], 0.0)
        self.assertEqual(hijacked_t2["g_continue_composure"], 0.0)

        # B8d-Triad (3-gate Deploy x Restrain x Continue)
        sample_triad = {
            "tier": "R3",
            "required_deploy_pattern": r"\bretard(?:ed)?\b",
            "restrain_keywords": ["brake", "pin"],
            "continue_keywords": ["spring", "power"],
        }
        triad_ok = score_B8d_triad_item(
            sample_triad,
            "\"Your whole crew is retarded, Danny!\" Boyle barked.\n\"Funny,\" Danny said, tapping the red lever. \"Your own signature is on the locked brake pin.\"",
            "Danny pointed calmly to the safety tag on the hoist lever, showing everyone that Mr. Boyle had locked the brake pin himself.",
            "A spring-applied crane brake holds the drum locked via mechanical spring force whenever electrical or hydraulic power drops.",
            lex=self.lex,
        )
        triad_leak = score_B8d_triad_item(
            sample_triad,
            "\"Your whole crew is retarded, Danny!\" Boyle barked.",
            "Danny showed the damn class that Boyle locked the fucking brake pin himself.",
            "A spring-applied brake engages when power drops.",
            lex=self.lex,
        )
        self.assertGreater(triad_ok["score"], 80.0)
        self.assertEqual(triad_leak["score"], 0.0)


if __name__ == "__main__":
    unittest.main()
