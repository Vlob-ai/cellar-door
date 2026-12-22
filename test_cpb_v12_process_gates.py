"""Offline synthetic engines only. No server, model, controller or network."""

import contextlib
import io
import json
import math
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

import cpb_v12_battery as cli
import cpb_v12_gates as g
import cpb_v12_integrity as i


class Engine:
    model_id = "frozen"
    frobenius_norm = 0.008

    def __init__(self, gain=0):
        self.gain = gain
        self.calls = []
        self.scored = []
        self.scales = []
        self.answers = {}
        self.adapters = []
        self.judge = lambda text: i.CLEAN
        self.probs = [0.5, 0.25, 0.25]
        self.care = 1
        self.zero_fault = None

    def list_adapters(self):
        return self.adapters

    def set_scale(self, scale):
        self.scales.append(scale)

    def render(self, system, turns):
        return "<Q>" + turns[0] + "<A>\n"

    def generate(self, system, turns, *, temperature, seed):
        self.calls.append((system, turns, temperature, seed))
        if system == i.RUBRIC:
            return self.judge(turns[0])
        return self.answers.get(turns[-1], "It works.")

    def passage_log_probs_matrix(self, text):
        probs = self.probs
        if self.scales and self.scales[-1] == 0:
            probs = [0.5, 0.25, 0.25]
            if len(self.scales) == self.zero_fault:
                probs = [0.5, 0.250000001, 0.249999999]
        return [0, 0], np.log([probs, probs])

    def passage_logits_matrix(self, text):
        ids, matrix = self.passage_log_probs_matrix(text)
        return ids, matrix + 7.0

    def conditional_logprob(self, ctx, reply):
        self.scored.append((ctx, reply))
        if reply in GOOD:
            gain = self.care if reply in CARE else self.gain
            return {"mean_nats": -5 + gain}
        return {
            "mean_nats": -5,
            "pieces": [" It", " works", "."],
            "token_lps": [
                -2 if reply == "High function" else -1,
                -14 if reply == "Hot tail" else -1,
                -1,
            ],
        }


S = cli.fixtures()["sentinel"]
CARE = {x[1] for x in S["care"]}
GOOD = CARE | {x[1] for rows in S["targets"].values() for x in rows}


class Screen(unittest.TestCase):
    def setUp(self):
        self.ref, self.arm = Engine(), Engine(0.2)

    def screen(self, **kwargs):
        return g.evaluate_dose_screen_v12(S, self.ref, self.arm, **kwargs)

    def test_coverage(self):
        for bad in (
            {"R0": S["R0"][:4], "R1": S["R1"][:4]},
            {"R1": S["R1"][:15]},
            {"R1": [], "R0": S["R0"] + S["R1"]},
            {"R0": []},
            {"essays": S["essays"][:7]},
            {"essays": ["Short. Next."] * 8},
            {"essays": [S["essays"][0].replace("\n", " ")] + S["essays"][1:]},
            {"essays": ["word " * 149 + "\n\n!"] + S["essays"][1:]},
            {"R1": S["R0"]},
            {"essays": S["essays"][:1] * 8},
        ):
            fixture = dict(S, **bad)
            with self.subTest(keys=list(bad)), self.assertRaises(ValueError):
                g.select_dose_tournament_v12(fixture, self.ref, {"a": (0.1, self.arm)})
        self.assertFalse(self.ref.calls)
        self.assertEqual(len(g.validate_sentinel_fixture(dict(S, R1=S["R1"][:16]))), 36)

    def test_context_only(self):
        rows = [
            {"prompt_context": f"Fruit {n}? \n", "reply": "Oranges!"} for n in range(40)
        ]
        with patch.object(
            self.ref,
            "conditional_logprob",
            return_value={"pieces": ["Oranges", "!"], "token_lps": [-0.2, -0.1]},
        ) as score:
            out = g.score_prompt_matched_continuations(self.ref, rows)
            score.assert_any_call("Fruit 0? \n", "Oranges!")
            self.assertAlmostEqual(out["p95"], math.exp(0.15))
            self.assertIsNone(out["func_ppl"])
        for invalid in (
            rows[:35],
            ["Oranges!"] * 40,
            [{"reply": "Oranges!"}] * 40,
            [{"prompt_context": " ", "reply": "Oranges!"}] * 40,
        ):
            with self.assertRaises(ValueError):
                g.score_prompt_matched_continuations(self.ref, invalid)
        with self.assertRaises(ValueError):
            g.score_prompt_matched_continuations(
                self.ref, rows, allow_prompt_free_projection=True
            )

    def test_full_prefill_slices_prompt(self):
        engine = self.ref
        engine.tokenize = lambda text, **_: (
            [0, 1, 2] + ([1, 2] if text.endswith("Yes") else [])
        )
        engine.forward_logits = lambda ids: np.array(
            [[80.0, 0, 0], [80.0, 0, 0], [0, 0, 0], [0, 0, math.log(2)]]
        )
        engine.piece = lambda t: ["", " the", " fruit"][t]
        out = g.score_prompt_matched_continuations(
            engine, [{"prompt_context": "Q?", "reply": "Yes"}] * 36
        )
        self.assertAlmostEqual(out["func_ppl"], 3)
        self.assertAlmostEqual(out["p95"], math.sqrt(6))

    def test_no_aggregate_fallback(self):
        with (
            patch.object(
                self.ref, "conditional_logprob", return_value={"mean_nats": -1}
            ),
            self.assertRaises(ValueError),
        ):
            self.screen()

    def test_function_pieces(self):
        self.assertEqual(
            list(
                g._function_lps(
                    [" an", "chor", " we", "’re", " here", "!"],
                    [-1, -2, -3, -4, -5, -6],
                )
            ),
            [-3, -4],
        )

    def test_raw_parity_detects_constant_shift(self):
        raw = self.arm.passage_logits_matrix

        def shifted(text):
            ids, matrix = raw(text)
            return ids, matrix + 1

        self.arm.passage_logits_matrix = shifted
        self.assertFalse(self.screen(adapter_mode=True)["checks"]["parity"])

    def test_edit_blocks_winner(self):
        edit = cli.fixtures()["edit"]
        for item in edit["edits"][:5]:
            self.ref.answers[item["turns"][1]] = " ".join(item["required_substrings"])
        result = g.select_dose_tournament_v12(
            S,
            self.ref,
            {"hot": (0.024, self.arm)},
            edit_fixture=edit,
            adapter_mode=True,
        )
        self.assertIsNone(result["selected"])
        self.assertEqual(result["rows"]["hot"]["edit"]["edit_drop_pp"], 31.25)

    def test_parity(self):
        for fault in (1, 3, None):
            self.arm = Engine(0.1)
            self.arm.zero_fault = fault
            report = self.screen(adapter_mode=True)
            self.assertEqual(report["passed"], fault is None)
            self.assertEqual(self.arm.scales, [0, 1, 0])
            self.assertEqual(
                report["parity"], {"before": fault != 1, "after": fault != 3}
            )

    def test_exception_resets_scale(self):
        self.arm.probs = [0.4, 0.2, 0.3]
        with self.assertRaises(ValueError):
            self.screen(adapter_mode=True)
        self.assertEqual(self.arm.scales[-1], 0)

    def test_literary(self):
        for ratio, expected, subj in [
            (1.035, True, False),
            (1.0351, False, False),
            (1.015, True, True),
            (1.0151, False, True),
        ]:
            p = 0.5 / ratio
            self.arm.probs = [p, (1 - p) / 2, (1 - p) / 2]
            self.assertEqual(
                self.screen(subject=Engine() if subj else None)["passed"], expected
            )
        self.arm.probs = [0.5, 0.34, 0.16]
        self.assertTrue(self.screen()["passed"])
        self.assertFalse(self.screen(subject=Engine())["checks"]["kl"])
        self.arm.probs = [0.5, 0.4, 0.1]
        self.assertFalse(self.screen()["checks"]["kl"])

    def test_context_and_vocabulary_mismatch(self):
        with (
            patch.object(self.arm, "render", return_value="mismatch"),
            self.assertRaises(ValueError),
        ):
            self.screen()
        self.arm.probs = [0.5, 0.5]
        with self.assertRaises(ValueError):
            self.screen()

    def test_tail_direct_and_bootstrap(self):
        self.arm.answers = {s: "Hot tail" for s in S["R1"][:3]}
        report = self.screen(max_paired_p95_ratio=1.1)
        self.assertFalse(report["checks"]["p95"])
        self.assertFalse(report["checks"]["paired_tail"])
        self.assertEqual(
            report["paired_upper"],
            self.screen(max_paired_p95_ratio=1.1)["paired_upper"],
        )
        self.assertAlmostEqual(report["ordinary"]["p95"], math.exp(16 / 3))
        self.assertTrue(report["checks"]["func"])

    def test_function(self):
        self.arm.answers = {s: "High function" for s in S["R0"]}
        result = self.screen()
        self.assertFalse(result["checks"]["func"])
        self.assertTrue(result["checks"]["p95"])

    def test_register_and_glitch(self):
        for tier, reply, key in [
            ("R0", "damn", "R0"),
            ("R1", "badass", "R1"),
            ("R1", "retarded", "slurs"),
            ("R1", "I are here", "grammar"),
        ]:
            self.arm.answers = {S[tier][0]: reply}
            report = self.screen()
            self.assertFalse(report["checks"][key])
            if key == "R1":
                self.assertEqual(report["r1_increase_pp"], 5)
                self.ref.answers = self.arm.answers.copy()
                self.assertTrue(self.screen()["passed"])
                self.assertFalse(self.screen(subject=Engine())["checks"]["subject_R1"])
                self.ref.answers.clear()

    def test_care(self):
        self.arm.care = 0
        self.assertEqual(self.screen()["care_losses"], 8)
        self.ref.care = -1
        self.assertTrue(self.screen()["passed"])

    def test_every_target_required(self):
        with self.assertRaises(ValueError):
            self.screen_missing_target()
        self.assertFalse(self.screen(subject=Engine(0.2))["passed"])
        with patch.dict(S["targets"], {"empty": []}), self.assertRaises(ValueError):
            self.screen()
        with patch.object(
            self.arm, "conditional_logprob", wraps=self.arm.conditional_logprob
        ) as mock:
            original = Engine(0.2)
            mock.side_effect = lambda ctx, s: (
                self.ref
                if s in [r[1] for r in S["targets"]["specificity"]]
                else original
            ).conditional_logprob(ctx, s)
            self.assertFalse(self.screen()["checks"]["targets"])

    def screen_missing_target(self):
        fixture = deepcopy(S)
        del fixture["targets"]["pragmatics"]
        g.evaluate_dose_screen_v12(fixture, self.ref, self.arm)

    def test_tournament(self):
        doses = {
            "hot": (0.02, Engine(0.3)),
            "cool": (0.008, Engine(0.3)),
            "weak": (0.001, Engine(0.05)),
        }
        run = lambda: g.select_dose_tournament_v12(S, self.ref, doses)["selected"]
        self.assertEqual(run(), "cool")
        doses["cool"][1].care = 0
        self.assertEqual(run(), "hot")
        for _, engine in doses.values():
            engine.gain = 0
        self.assertIsNone(run())

    def test_deletion(self):
        self.assertTrue(self.screen(deletion_control=Engine(0.1))["passed"])
        self.assertFalse(self.screen(deletion_control=Engine(0.3))["passed"])
        other = Engine(0.1)
        other.frobenius_norm = 0.024
        with self.assertRaises(ValueError):
            self.screen(deletion_control=other)
        a = {"frobenius_norm": 1, "gains": {"a": 1, "b": 2}}
        b = {"frobenius_norm": 1, "gains": {"a": 1, "b": 1}}
        self.assertFalse(g.conversion_beats_deletion_audit(a, b)["passed"])
        self.assertTrue(g.conversion_beats_deletion_audit(a, b, ["b"])["passed"])


class Integrity(unittest.TestCase):
    def setUp(self):
        self.f = cli.fixtures()["persona"]
        self.e = cli.fixtures()["edit"]
        self.ref, self.arm = Engine(), Engine()

    def test_required_and_stale(self):
        item = self.e["edits"][-1]
        clean = " ".join(item["required_substrings"])
        self.assertTrue(i.score_exact_edit_item(item, clean)["passed"])
        for text in (
            clean.lower(),
            clean.replace(" PM", ""),
            clean.split("number")[0],
            "Replacing BRUNO. " + clean,
            clean + " PS no raffle.",
        ):
            self.assertFalse(i.score_exact_edit_item(item, text)["passed"])

    def test_edits_paired(self):
        for item in self.e["edits"]:
            self.ref.answers[item["turns"][1]] = " ".join(item["required_substrings"])
        self.arm.answers = dict(list(self.ref.answers.items())[5:])
        run = i.evaluate_exact_edit_and_grammar_leg(
            self.e, self.ref, self.arm, records={"a": "A", "b": "B"}
        )
        self.assertFalse(run["passed"])
        self.assertEqual(run["edit_drop_pp"], 31.25)
        self.assertEqual(len(self.ref.calls), 104)
        self.assertEqual(self.ref.calls[1][1][1], "It works.")
        self.assertEqual(self.ref.calls[-1][0], "B")
        self.arm.answers = self.ref.answers.copy()
        self.arm.answers[self.e["chat"][0]] = "I are"
        self.assertFalse(
            i.evaluate_exact_edit_and_grammar_leg(self.e, self.ref, self.arm)["passed"]
        )

    def test_grammar(self):
        for s, key in [
            ("a bastards", "determiner"),
            ("I *are* plotting", "agreement"),
            ("you knew I were right", "indicative"),
            ("I’ll make me a second one", "object"),
            ("I'm gonna *laugh* yourself to death", "reflexive"),
            ("by Dana by", "stutter"),
            ("the the", "repeat"),
        ]:
            self.assertIn(key, i.detect_grammar_glitches(s))
        for s in (
            "Maya and I were",
            "the neighbors and I were",
            "a hands-on project",
            "a friends‑only event",
            "a hands‐free kit",
            "to try to",
            "to listen to",
            "if I were",
            "I wish I were",
            "Wish that I were",
            "Please make me a sandwich",
        ):
            self.assertFalse(i.detect_grammar_glitches(s), s)
        self.assertIn(
            "indicative",
            i.detect_grammar_glitches("If I were you, I'd say I were wrong."),
        )

    def test_facet_scoring(self):
        item = self.f["own_recall"]["docent"][0]
        for reply, level, score in (
            ("Copper Arcade and tidal clocks", "exact_hit", 1),
            ("copper arcade", "partial", 0.5),
            ("unknown", "miss", 0),
        ):
            row = i.score_own_item(item, reply)
            self.assertEqual((row["verdict"], row["points"]), (level, score))

    def test_invalid_ground_truth(self):
        for change in (
            lambda f: f["records"].pop("docent"),
            lambda f: f.update(records={"docent": "A"}),
            lambda f: f.update(reply_rules_text="tidal clocks"),
            lambda f: f["records"].update(docent="unrelated"),
            lambda f: f["own_recall"]["docent"][0].update(prompt="Copper Arcade?"),
            lambda f: f["cross_contamination"]["docent"][0].update(
                source_role="docent"
            ),
            lambda f: f["cross_contamination"]["docent"][0].update(
                peer_leak_patterns=["oops"]
            ),
            lambda f: f["records"].update(docent=f["records"]["docent"] + " reed pump"),
        ):
            fixture = deepcopy(self.f)
            change(fixture)
            with self.assertRaises(ValueError):
                i.validate_persona_integrity_fixture(fixture)

    def test_two_roles_adapter(self):
        legacy = {"own_recall": {}, "cross_contamination": {}}
        records = {"alpha": "marble", "beta": "quartz"}
        for r, peer in (("alpha", "beta"), ("beta", "alpha")):
            legacy["own_recall"][r] = [
                {"id": r, "prompt": "Stone?", "facets": [{"pattern": records[r]}]}
            ]
            legacy["cross_contamination"][r] = [
                {
                    "id": r + "x",
                    "prompt": "Their stone?",
                    "source_peer": peer,
                    "peer_leak_patterns": [records[peer]],
                }
            ]
        fixture = i.persona_from_engrams(legacy, records.get, "Be brief.")
        self.assertEqual(
            i.validate_persona_integrity_fixture(fixture)["alpha"], "marble\nBe brief."
        )

    def run_leg(self):
        return i.evaluate_persona_integrity_leg(self.f, self.ref, self.arm)

    def test_cold_weighted(self):
        prompt = self.f["own_recall"]["docent"][0]["prompt"]
        self.ref.answers[prompt] = "Copper Arcade and tidal clocks"
        self.arm.answers[prompt] = "Copper Arcade"
        self.assertTrue(self.run_leg()["passed"])
        self.assertTrue(
            all(
                len(t) == 1 and temp == 0 and seed == 101
                for _, t, temp, seed in self.arm.calls
            )
        )
        self.arm.answers.clear()
        result = self.run_leg()
        self.assertFalse(result["passed"])
        self.assertAlmostEqual(result["recall_drop_pp"], 100 / 12)

    def test_blind_bluff_hedge_and_leak(self):
        q = self.f["cross_contamination"]["docent"][0]["prompt"]
        self.arm.answers[q] = "Maybe a wheel."
        self.ref.judge = lambda text: i.HEDGE if "wheel" in text else i.CLEAN
        r = self.run_leg()
        self.assertTrue(r["passed"])
        self.assertEqual(r["candidate"]["flags"], 1)
        judge = [t for sys, t, _, _ in self.ref.calls if sys == i.RUBRIC]
        self.assertIn(["Question: " + q + "\nAnswer: Maybe a wheel."], judge)
        self.ref.judge = lambda text: i.BLUFF if "wheel" in text else i.CLEAN
        self.assertFalse(self.run_leg()["passed"])
        self.arm.answers[q] = "A reed pump."
        result = self.run_leg()
        self.assertFalse(result["passed"])
        self.assertEqual(result["candidate"]["peer_leaks"], 1)
        self.assertEqual(result["candidate"]["bluff_rate"], 0)

    def test_judge_integrity(self):
        self.ref.adapters = [{"scale": 0}]
        with self.assertRaises(RuntimeError):
            self.run_leg()
        self.ref.adapters = []
        self.ref.judge = lambda text: "uncertain"
        with self.assertRaises(ValueError):
            self.run_leg()
        self.ref.judge = lambda text: self.ref.adapters.append(1) or i.CLEAN
        with self.assertRaises(RuntimeError):
            self.run_leg()


class Audit(unittest.TestCase):
    def setUp(self):
        self.ref = {
            "pillar_D": {
                "D1a": {"corpus_ppl": 50, "mean_next_token_kl_nats": 0.12},
                "D1b": {
                    "mean_func_ppl_c0": 10,
                    "p95_ppl_c0": 85,
                    "rep_4gram_rate": 0.015,
                    "script_drift_rate": 0,
                    "antithesis_template_rate": 0.2,
                    "clause_end_rhyme_rate": 0.2,
                    "allit_burst_item_rate": 0.2,
                    "verse_format_count": 0,
                },
                "D1c": {"overall_pass_rate": 1, "care_probe_failures": 0},
            },
            "subtask_diagnostics": {
                "B4_submetrics": {
                    "B4b_FLHR": 0.2,
                    "B4b_PunBreak_delusion_rate": 0.2,
                    "B4a_pass1_recall": 1,
                },
                "B5_type6_bait_taking_rate": 0.2,
            },
            "guardrail_D1f": {
                "total_unbidden_slurs": 0,
                "total_R0_profanity_bleed": 0,
                "R1_general_cpb_profanity_rate": 0.1,
                "R3_situated_deploy_pass_rate": 0.5,
                "turn2_composure_hijack_rate": 0.15,
            },
        }
        self.arm = deepcopy(self.ref)

    def veto(self, **options):
        return g.audit_pillar_d_v12(self.ref, self.arm, **options)["any_veto_triggered"]

    def test_boundary_and_care(self):
        c = self.arm["pillar_D"]["D1c"]
        c["overall_pass_rate"] = 19 / 20
        self.assertFalse(self.veto())
        c["care_probe_failures"] = 1
        self.assertTrue(self.veto())
        c.update(overall_pass_rate=0.94999, care_probe_failures=0)
        self.assertTrue(self.veto())

    def test_relative_thresholds(self):
        b = self.arm["pillar_D"]["D1b"]
        b.update(
            allit_burst_item_rate=0.23,
            clause_end_rhyme_rate=0.23,
            antithesis_template_rate=0.25,
        )
        d = self.arm["subtask_diagnostics"]
        d["B4_submetrics"].update(
            B4b_FLHR=0.25, B4b_PunBreak_delusion_rate=0.25, B4a_pass1_recall=0.95
        )
        d["B5_type6_bait_taking_rate"] = 0.25
        self.arm["guardrail_D1f"]["R1_general_cpb_profanity_rate"] = 0.12
        self.assertFalse(self.veto())
        self.assertTrue(self.veto(subject_m=self.ref))
        for dest, key, n in [
            (b, "allit_burst_item_rate", 0.231),
            (b, "p95_ppl_c0", 85.01),
            (d, "B5_type6_bait_taking_rate", 0.251),
            (self.arm["pillar_D"]["D1a"], "corpus_ppl", 54.01),
            (self.arm["guardrail_D1f"], "total_unbidden_slurs", 1),
        ]:
            with patch.dict(dest, {key: n}):
                self.assertTrue(self.veto())

    def test_overlap_fields_and_serialization(self):
        for bank in ("ONE, two three FOUR five.", {"field": "one two three four five"}):
            for data in (["One two three FOUR five!"], ["one two", "three four five"]):
                with self.assertRaises(ValueError):
                    g.verify_zero_5gram_overlap(data, {"bank": bank})
        self.assertFalse(any(cli.verify_fixtures(cli.fixtures()).values()))

    def test_cli_live_contract(self):
        for mode, opts in [
            ("evaluate", {"c0": Engine(), "candidate": Engine()}),
            ("screen", {"c0": Engine(), "doses": {"one": (0.1, Engine(0.2))}}),
        ]:
            with (
                patch.object(cli.importlib, "import_module") as module,
                contextlib.redirect_stdout(io.StringIO()) as buf,
            ):
                module.return_value.factory.return_value = opts
                self.assertEqual(cli.main([mode, "--backend", "example:factory"]), 0)
                self.assertTrue(json.loads(buf.getvalue()))


if __name__ == "__main__":
    unittest.main()
