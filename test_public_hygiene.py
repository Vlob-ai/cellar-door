"""Release checks for source archives, working files and the Git index."""
import hashlib
import io
import struct

from smoke import BASE_SHA256, SIDECAR, verify_sidecar
import os
from pathlib import Path
import re
import subprocess
import unittest
from unittest.mock import patch
import unicodedata

ROOT = Path(__file__).resolve().parent

# Keep removed names and quotations out of the distribution, including this file.
# Entries are SHA-256 of one to four lower-case ASCII words joined with spaces.
DENIED = {
    "00c5949a88d9359b8892a4dca01e8336fb0a54ee2c405b3d3981147459b8350f",
    "1201d81df59b8e1a74f6ee6a3cd06dd02e9493bc53765dabfc5578a7581ceb5b",
    "160c4e2272d6590239634016b5da49f0cce35fce83d9409d3064e2cd974d84ad",
    "1f7412b00a0abbbaaf3901f577ea80275f1f1a065474cf24847c8af84c90559d",
    "1ff838dc6ca9680d88455341118157d59a055fe6d0e3870f9c002847bebe4663",
    "22c4bdb88954e9aa60aedaf588640760113307fb4f27a6d03bd1f274e7e6a617",
    "25abe547ae8db5b3c0d8c6b55ad45ec39b0f703efccd3770b8bec7330562d4b9",
    "2614eed2280ac1a9db6203258270db85013c2321e22584a36110966ad0482180",
    "29f5a042a8db9485a1878842eb14b3f8dce14f6a36028841d8b5c466cae969a2",
    "2cd6e11ec7247d2318b8ed7673866727770d8360dea52ee11c0fd19a9883f01a",
    "3162cd94e257aef07f14fba15ddc32e0fc0c602172fd8654753e73cc88465195",
    "331af780f6bfe332b25ff2abd6879808e93e8507c05c39536b888ceb977660a9",
    "39b9ff254c82e47496efb1194f2ff85aa877c76bd7ffd04fcf85e726e9611359",
    "3c0e6123f0ae556a1be1dd30c93418951a893e2bd8cb970d145567d91e4453c7",
    "4135aa9dc1b842a653dea846903ddb95bfb8c5a10c504a7fa16e10bc31d1fdf0",
    "437c51aeb0a917e3bb04127ee6dc1809304ac959bb28269d0a70673372835913",
    "4ace2eb3400b814ac5fe62d8d30c8c73e81aa01416cb454d24053654fb930714",
    "4b493fc85b64fc1e6ffe2965d8a82a11810a8a9d5a76c1f43a8a6ba974e2ee94",
    "59b090259497e10e9db8e9e286dabdd86bc5be8aaab16f12f78f731ebf85590f",
    "5b79c2267b09558acaa8acfb9b4e2ebbab535fe4a857a8bb55d7f10fd61819e6",
    "610ff5f3793d4ce8594bbd3b1ce1053085c523c9ce923634c8f8bc6dc7b01346",
    "6ad62a755c933279e193d183845ef89d86241369778d9b13da2441555ec67255",
    "6bf3d7f77d878d880a274272b6717bb4dafd5e147573060980ec2028d63ecaa3",
    "6c937ed5022b56b5cb4c4be01afe11a97ca425fb1a27424b1369b185bb6effe9",
    "6f2126ad934e34261ef25518cf4f5cff11b2408526a185282d0c638ef93d7a28",
    "72778230197ae602e3ce65ea404767737d7ff07974ca1ac9e7e4575934caeaf9",
    "78b661ebb6f26911958eec3e01ecfe2aa8e1cd98c467ff9f9b3c20e29381c6ab",
    "79cccff461897af5cec2e970dfc53bc69ff6322f1df48f71817d100f28aec30a",
    "7beb4f613894ca1a6f8133e6431d6b214507701d04e26bb60a79939255fa9b85",
    "7c3d27b3b29b5d74894ef46cec1476fed1aaaf5ba22dcc11a4d409ed10ee0d78",
    "7c97df823058ad98a8563eee15b5e07d68eb4a75de8d99dfe768ee7b3e6149f5",
    "88955a1d38f42901e6c61a8c61198ec4c82d62b559860dee427200a6b5187723",
    "889bc9c21f29dadf1ec66def76715e84329ec7d6387429b7b410e17c76770662",
    "934a11e602682e862b4b4d1f881ae8da1e097e3f6964bd780e5bb1fb798a6fdd",
    "94f9136684d0b6f3a379746ba252ee9576f7f34c9a0c405922e849064695091f",
    "9dee557ebad2b06070683b0304c112fa94f817a8f37c3a12266375899e8bf9b9",
    "9e523caee597e2f82d066e0541184def343f1563c6019b133587c51ce791b664",
    "9f0c989dd3e4c7a6ef5512d6347a9af24b95ee886e9874edbebf2055166c5ed6",
    "a0052ab69fec1d8c95743df05a060c9048907e795e1a7dec2a9feb5f5d45c33b",
    "aa87baa86671f9a47f861df85f8037657c386e8c55da5ab2ce4287f85e0167b7",
    "adedd38b9690636f74aa35a7efafbe75213dc379dd12a007e4d92ac980525017",
    "aefe4867ea407215f6c85fc459306f2451950efbe8ea2e91fe5521c249368b88",
    "afcc9041b232808012fdb00422dc6e9d1d822702543e4050677c130146b45ec0",
    "b1dce53a54534287ddb07be8dddf1f89ad47a0b53195895d13b3f245e852302c",
    "b3343bb2b9f1328103ba5045466965a699285f89db31bacedb75908445c58a27",
    "b3cb76f155b2e0d39c8cec6987dd85cae92982fa1a45ca51b95c6bba9c051da3",
    "b921244575f3665998072387c74a400909fdffc84b9e1184209bc238cb975e24",
    "bc691003939b33f22ac89afc39417969b3240c6fba15b987c3e9a576cdb15b0b",
    "be17b5351efd63616e5a9e59e39c2eac68acc748fe75da63a0c68b93444133d2",
    "beb6c67a9ba484cd4cf9ce6de2628d1716b117511024b8672f5a098fff955087",
    "c0e7aec81a1a194e9f54f6b297f6544041188c741ae8f55c2133b5c510a7dc1d",
    "c48fee4ea1a9af17060113df092fb040c97aebd149239172ccc7c10afed6e082",
    "c49f5c941283df219a720643496bf9d89ad4bedb386710a50671a8aeba10ca00",
    "cd0a0d037fd368454b3a0fcb9daca932a699186dad30ac2298991138e4430a3d",
    "cfefd8223cf58909459db3e7cfddea3b56427b567762019e208dae313e95c7a1",
    "d18f2be71929fa6fe099a29e6bee5558b094323e0844f072752b002c834a86a8",
    "d3fcec076defcc24c809cfb5f0d4b4039d2196b8b4c2d58e9fc5333b81fffe21",
    "d5dcb0fc4bb613a06785eaeb1bba879bf702c3a26b43d9f26dcbf0cb5ecc2f8e",
    "e7356c5332a3dc172307d7d27b86c3b852b08334cbf292d93965c4566ffacf99",
    "ec17942ab3b9cbb983265107900b187994e0b165ed37b7f915ea0871ee62b41c",
    "eec7787b4cd414f68ffd29de27f005a973d7c04c75305f043f5d7a323d941b73",
    "eee11b8ff55a0c33790786fc8b3a2c6dc80364af1e8186441f8dea8792f231c4",
    "f834e0687cfb128c59f7470608363369fc17f3ee8228c2cdfe2848712d15474b",
    "fc10119afd196f8236fffcd9a499d59aaff2b77d06408d04525dc82ac6f5e8fd",
    "fdbf9c8610d5f2d615ae3253addd0da9fd30e60487559fe7e121f657065f2f82",
}
INTERNAL = re.compile(
    r"(?<![a-z0-9])(?:w?s[r]1|r[b]1|g[35]|d[3]|v[8]|e1[1-9]|e2[01])(?![a-z0-9])"
    r"|#d[0-9]+|[cd]:[\\/]", re.I
)


def violation(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    if INTERNAL.search(text):
        return "internal label or local path"
    return denied_phrase(text)


def denied_phrase(text):
    words = re.findall("[a-z0-9]+", text)
    for size in range(1, 5):
        for parts in zip(*(words[i:] for i in range(size))):
            digest = hashlib.sha256(" ".join(parts).encode()).hexdigest()
            if digest in DENIED:
                return f"restricted phrase {digest[:12]}"


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


VENDOR = "Muse"
MODEL = VENDOR + "-Glimmer"
BASE_FILE = MODEL + "-1.5-30B-Q4_K_M.gguf"


def check_header(raw):
    verify_sidecar(raw)
    stream = io.BytesIO(raw)

    def unpack(fmt):
        return struct.unpack("<" + fmt, stream.read(struct.calcsize("<" + fmt)))

    def string():
        size, = unpack("Q")
        return stream.read(size).decode("utf-8")

    magic, version, count, fields = unpack("4sIQQ")
    if (magic, version, count, fields) != (b"GGUF", 3, 44, 6):
        raise ValueError("Unexpected GGUF layout")
    expected = {
        "general.architecture": MODEL.lower(),
        "general.type": "adapter",
        "adapter.type": "lora",
        "adapter.lora.alpha": 1.0,
        "cellar_door.base_sha256": BASE_SHA256,
    }
    # Identify the frozen build tag without repeating it in source.
    tag = "cellar_door.edit_id"
    for _ in range(fields):
        key = string()
        kind, = unpack("I")
        if violation(key) or kind not in (6, 8):
            raise ValueError("Unexpected metadata")
        value = string() if kind == 8 else unpack("f")[0]
        if key == tag:
            if denied_phrase(value.casefold()):
                raise ValueError("Restricted build tag")
            if hashlib.sha256(value.encode()).hexdigest() != "eedd0978c0227f92de8b5dd689c2fa5a4633dcb3ab689f771c25ee22850334ef":
                raise ValueError("Unexpected build tag")
        elif value != expected.pop(key):
            raise ValueError("Unexpected field value")
        elif kind == 8 and key != "general.architecture" and violation(value):
            raise ValueError("Restricted metadata")
    if expected:
        raise ValueError("Missing metadata")

    names = {f"blk.{layer}.{module}.weight.lora_{suffix}"
             for layer in range(28, 39) for module in ("attn_output", "ffn_down")
             for suffix in ("a", "b")}
    for _ in range(count):
        name = string()
        dims, width, height, dtype, offset = unpack("IQQIQ")
        if (violation(name) or name not in names or dims != 2
                or min(width, height) != 2 or dtype != 1):
            raise ValueError("Unexpected tensor")
        names.remove(name)


class PublicHygiene(unittest.TestCase):
    def check_file(self, name, raw):
        self.assertIsNone(violation(name), name)
        if name.lower().endswith(".gguf"):
            self.assertEqual(name, SIDECAR)
            check_header(raw)
            return
        text = raw.decode("utf-8", "replace").replace("\\0", "")
        if name == "SETUP.md":
            filename = BASE_FILE
            text = re.sub(r"(?<![\\w.-])" + re.escape(filename) + r"(?![\\w.-])", "base.gguf", text)
        self.assertIsNone(violation(text), name)

    def test_pinned_sidecar(self):
        raw = (ROOT / SIDECAR).read_bytes()
        check_header(raw)
        with self.assertRaises(ValueError):
            check_header(raw[:-1] + bytes([raw[-1] ^ 1]))
        with self.assertRaises(AssertionError):
            self.check_file("extra.gguf", raw)

    def test_model_identifier_scope(self):
        model = MODEL.encode()
        filename = model + b"-1.5-30B-Q4_K_M.gguf"
        self.check_file("SETUP.md", filename)
        for file, text in [("README.md", filename), ("SETUP.md", model),
                           ("SETUP.md", filename + b".bak"), ("SETUP.md", filename + b" " + model)]:
            with self.subTest(file=file), self.assertRaises(AssertionError):
                self.check_file(file, text)

    def test_working_tree(self):
        for folder, dirs, names in os.walk(ROOT, onerror=self.fail):
            dirs[:] = [d for d in dirs if d != ".git"]
            for name in dirs + names:
                path = Path(folder, name)
                self.assertFalse(path.is_symlink(), path)
            for name in names:
                path = Path(folder, name)
                self.check_file(path.relative_to(ROOT).as_posix(), path.read_bytes())

    @unittest.skipUnless((ROOT / ".git").exists(), "source archive without Git index")
    def test_index(self):
        self.assertIn(SIDECAR.encode(), git("ls-files", "-z").split(b"\0"))
        for entry in git("ls-files", "--stage", "-z").split(b"\0"):
            if not entry:
                continue
            meta, name = entry.decode("utf-8").split("\t", 1)
            mode, oid, stage = meta.split()
            self.assertEqual(stage, "0", name)
            self.assertIn(mode, ("100644", "100755"), name)
            self.assertNotIn("__pycache__", name.lower().split("/"))
            self.assertFalse(name.lower().endswith(".pyc"), name)
            self.check_file(name, git("cat-file", "blob", oid))

    def test_normalization(self):
        with patch.dict(globals(), DENIED={hashlib.sha256(b"two words").hexdigest()}):
            self.assertTrue(violation('("TWO", "words")'))
            self.assertFalse(violation("two wordsmiths"))
