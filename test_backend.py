"""No GPU, server, credentials or model files needed."""
import hashlib
import io
import settings
import b13526_logits as logits
from smoke import BASE_SHA256, SIDECAR_SHA256
import json
from unittest import TestCase
from copy import deepcopy
from unittest.mock import MagicMock, patch

import llama_client as client
import run_baseline as rb
import screen
from settings import ROOT


class TestBackend(TestCase):
    def test_bad_manifest(self):
        import smoke
        path = ROOT / "frozen/freeze_manifest.json"
        read = type(path).read_bytes
        original = json.loads(read(path))
        for field in ("bytes", "sha256", "inventory", "version"):
            changed = deepcopy(original)
            if field == "version":
                changed["battery_version"] = "stale"
            elif field == "inventory":
                del changed["files"]["frozen/dev.json"]
            else:
                changed["files"]["frozen/dev.json"][field] = 0

            def altered(p):
                return json.dumps(changed).encode() if p == path else read(p)

            with self.subTest(field=field), patch.object(type(path), "read_bytes", altered):
                with self.assertRaises(ValueError):
                    smoke.verify_freeze_manifest()

    def test_driver_pin(self):
        sample = ROOT / "LICENSE"
        expected = hashlib.sha256(sample.read_bytes()).hexdigest()
        with patch.object(client, "DRIVER", sample):
            with patch.object(client, "DRIVER_SHA256", ""):
                with self.assertRaises(ValueError):
                    client.verify_model_identity(sample)
            with patch.object(client, "DRIVER_SHA256", expected):
                self.assertEqual(client.verify_model_identity(sample), expected)

    def test_native_prompt(self):
        with patch.object(client, "verify_model_identity", return_value="test"):
            server = client.LlamaServer(ROOT / "LICENSE", "fixture", use_cache=False)
        server._post_json = MagicMock(side_effect=[{"prompt": "native template"}, {"content": " ok", "stopped_eos": True}])
        row = server.chat([{"role": "user", "content": "hello"}])
        self.assertEqual(row["content"], "ok")
        self.assertEqual((row["prompt_context"], row["raw_content"]), ("native template", " ok"))
        self.assertEqual(server._post_json.call_args.args[1]["prompt"], "native template")

    def test_lora_start_and_readback(self):
        adapter = ROOT / "cellar-door-sidecar.gguf"
        for returned in (1.0, 0.5):
            with (self.subTest(returned=returned), patch.object(client, "LOGS_DIR"),
                  patch.object(client.socket, "socket"),
                  patch.object(client, "SERVER_EXE", ROOT / "LICENSE"),
                  patch.object(client, "query_gpu_state", return_value=(99999, 99999, 0)),
                  patch.object(client, "verify_model_identity", side_effect=[BASE_SHA256, SIDECAR_SHA256]),
                  patch.object(client.sp, "Popen") as launch,
                  patch.object(client.time, "sleep"),
                  patch.object(client.urllib.request, "urlopen") as get):
                launch.return_value.poll.return_value = None
                health = MagicMock()
                health.__enter__.return_value.status = 200
                get.side_effect = [health, io.BytesIO(json.dumps([{"id": 0, "scale": returned}]).encode())]
                server = client.LlamaServer(ROOT / "LICENSE", "test", use_cache=False, lora_path=adapter)
                server._post_json = MagicMock()
                if returned == 1:
                    with server:
                        cmd = launch.call_args.args[0]
                        self.assertEqual(cmd[cmd.index("--lora") + 1], str(adapter))
                        self.assertIn("--no-reasoning-preserve", cmd)
                        server._post_json.assert_called_once_with(
                            "/lora-adapters", [{"id": 0, "scale": 1.0}], timeout=30.0)
                        self.assertEqual(get.call_args.args[0], server.base_url + "/lora-adapters")
                else:
                    with self.assertRaisesRegex(RuntimeError, "readback"):
                        server.start()
                launch.return_value.terminate.assert_called_once()

    def test_same_base_separate_arms(self):
        adapter = ROOT / "cellar-door-sidecar.gguf"
        base = ROOT / "LICENSE"
        def digest(path):
            return SIDECAR_SHA256 if path == adapter else BASE_SHA256

        with (patch.object(settings, "ADAPTER", adapter), patch.object(settings, "ADAPTER_SCALE", 0.5),
              patch.object(client, "verify_model_identity", side_effect=digest),
              patch.object(logits, "verify_model_identity", side_effect=digest)):
            for role in ("C0", "B0", "CANDIDATE"):
                options = settings.adapter_options(role)
                server = client.LlamaServer(base, role, use_cache=False, **options)
                engine = logits.B13526LogitEngine(base, use_cache=False, **options)
                self.assertEqual(bool(engine.list_adapters()), role == "CANDIDATE")
                expected = BASE_SHA256
                if role == "CANDIDATE":
                    combo = f"{BASE_SHA256}:lora={SIDECAR_SHA256}:scale=0.500000"
                    expected = hashlib.sha256(combo.encode()).hexdigest()
                    self.assertEqual(client.candidate_digest(base), expected)
                self.assertEqual(server.model_sha256, expected)
                self.assertEqual(engine.model_id, expected)
                server._post_json = MagicMock(side_effect=[{"prompt": "<|start|>assistant"}, {"content": "ok"}])
                result = server.chat([])
                self.assertEqual(result["prompt_context"], "<|start|>assistant to=user<|message|>")
                self.assertEqual(server._post_json.call_args.args[1]["stop"], ["<|eot|>", "<|eom|>", "<|start|>"])
            with patch.object(logits, "_get_b13526_lib") as lib:
                dll = lib.return_value[0]
                dll.llama_set_adapters_lora.return_value = 0
                engine.ctx, engine.lora_adapter = 1, 2
                engine.set_lora_scale(0)
                dll.llama_set_adapters_lora.assert_called_with(1, None, 0, None)
                self.assertEqual(engine.model_sha256, BASE_SHA256)
                engine.set_lora_scale(0.5)
                self.assertEqual(engine.model_sha256, expected)
                engine.close()
                dll.llama_adapter_lora_free.assert_called_with(2)

    def test_stale_generation_bundle(self):
        stock = {"model_sha256": BASE_SHA256, "reference_chat": True}
        adapted = {"model_sha256": client.model_digest(BASE_SHA256, SIDECAR_SHA256, 1.0)}
        with (patch.object(settings, "ADAPTER", ROOT / "cellar-door-sidecar.gguf"),
              patch.object(settings, "ADAPTER_SCALE", 1.0),
              patch.object(rb, "verify_model_identity", return_value=BASE_SHA256),
              patch.object(client, "verify_model_identity",
                           side_effect=lambda path: SIDECAR_SHA256 if path == settings.ADAPTER else BASE_SHA256)):
            rb.verify_run_inputs(stock, stock, adapted, ROOT / "LICENSE")
            with self.assertRaisesRegex(ValueError, "protocol"):
                rb.verify_run_inputs(stock, {"model_sha256": BASE_SHA256})
            with patch.object(settings, "ADAPTER_SCALE", 0.5):
                with self.assertRaisesRegex(ValueError, "Candidate model changed"):
                    rb.verify_run_inputs(stock, stock, adapted, ROOT / "LICENSE")

    def test_adapter_pins(self):
        with self.assertRaises(ValueError):
            client.model_digest("wrong", SIDECAR_SHA256, 1.0)
        self.assertEqual(client.model_digest(BASE_SHA256, SIDECAR_SHA256, 0), BASE_SHA256)
        for invalid in (float("nan"), float("inf"), 0.0000001):
            with self.assertRaises(ValueError):
                client.model_digest(BASE_SHA256, SIDECAR_SHA256, invalid)

    def test_misaligned_tokens(self):
        probes = json.loads((ROOT / "fixtures/causal_patch_32.json").read_text("utf8"))
        engine = MagicMock()
        engine.conditional_logprob.return_value = {"mean_nats": -1}
        engine.score_text_logprobs.return_value = {"ppl": 1}
        engine.passage_log_probs_matrix.return_value = ([0], screen.np.zeros((1, 1)))
        _, ref = screen.evaluate_causal_32_probes(engine, probes)
        engine.passage_log_probs_matrix.return_value = ([1], screen.np.zeros((1, 1)))
        with self.assertRaises(ValueError):
            screen.evaluate_causal_32_probes(engine, probes, ref)

    def test_dev_generation_routing(self):
        data = rb.verify_freeze_manifest()
        examples = json.loads((ROOT / "fixtures/layered12.json").read_text("utf8"))
        with patch.object(rb, "LlamaServer") as server, patch.object(rb, "verify_model_identity", return_value="test"):
            engine = server.return_value.__enter__.return_value
            engine.chat.return_value = {"content": "example", "raw_content": " example", "prompt_context": "rendered"}
            bundle = rb.run_model_generation_sweep(ROOT / "LICENSE", "mock", data, examples)
        self.assertEqual(len(bundle["B4_layered12_diagnostic"]), 12)
        for task in ("B2", "C1", "C2"):
            self.assertTrue(bundle[task])
            for row in bundle[task]:
                self.assertEqual((row["prompt_context"], row["reply"]), ("rendered", " example"))
        self.assertEqual(len(bundle["B5"]), 63)
        self.assertEqual(len(bundle["C2"]), 45)
        self.assertEqual({r["hand"] for r in bundle["C2"]}, {"docent", "engineer", "critic"})

    def test_diagnostic_inputs_and_roles(self):
        data = rb.verify_freeze_manifest()
        prompts = rb.load_panel_hand_prompts()
        self.assertEqual(set(prompts), {"docent", "engineer", "critic"})
        for role in prompts:
            contrast = json.loads((ROOT / "fixtures" / (role + "_contrast.json")).read_text("utf8"))
            self.assertEqual(len(contrast["items"]), 20)
            self.assertTrue(all(set(row) == {"reply"} and row["reply"] for row in contrast["items"]))
        rows = json.loads((ROOT / "fixtures/layered12.json").read_text("utf8"))
        self.assertEqual({x["id"] for x in rows}, {f"B4-LAY-{i:02}" for i in range(1, 13)})
        banker = next(x for x in data["tasks"]["B4"]["B4e"] if x["id"] == "DEV-B4e-04")
        self.assertEqual(banker["text"], "Why did the banker leave his job? He just lost interest.")
        for x in rows:
            self.assertEqual(x["core_layers"], len(x["frames"]))
            self.assertTrue(x["hinges"] and x["clean_surface_for_test"])
        self.assertEqual(len(data["tasks"]["C2"]), 15)
