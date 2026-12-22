"""Phonological, lexical, associative-graph, and embedding primitives for CPB-v1.

Runs strictly offline using staged corpora in CPB_ASSETS and CPU-only MiniLM.
Never downloads packages or NLTK resources.
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import pairwise, takewhile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np
import pysbd
from scipy.spatial.distance import jensenshannon

from verify_assets import predict as _gru_predict

ROOT = Path(__file__).resolve().parent
from settings import ASSETS, MINILM
PROJECT_ROOT = ROOT
PACKAGES = ASSETS / "packages"
CMU_DIR = PACKAGES / "cmudict" / "data"

WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)*")

# Closed-class English function words / clitics that destress in normal connected speech
# (Selkirk 1984/1996 prosodic cliticization; explains the citation-form 32.95% vs ~82% ISI gap).
CLOSED_CLASS_CLITICS: Set[str] = {
    "a", "an", "the",
    "and", "or", "but", "nor", "so", "yet", "for",
    "in", "on", "at", "to", "of", "by", "with", "from", "as", "into", "onto", "upon",
    "than", "that", "if", "though", "while", "since", "until", "till",
    "i", "me", "my", "you", "your", "he", "him", "his", "she", "her", "it", "its",
    "we", "us", "our", "they", "them", "their", "who", "whom", "whose", "which",
    "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    "not", "no", "there", "this", "these", "those", "some", "any",
    "i'm", "you're", "he's", "she's", "it's", "we're", "they're",
    "i've", "you've", "we've", "they've", "i'd", "you'd", "he'd", "she'd", "we'd", "they'd",
    "i'll", "you'll", "he'll", "she'll", "we'll", "they'll",
    "isn't", "aren't", "wasn't", "weren't", "don't", "doesn't", "didn't",
    "won't", "wouldn't", "can't", "couldn't", "shouldn't", "haven't", "hasn't", "hadn't",
}

CONTENT_STOPWORDS: Set[str] = CLOSED_CLASS_CLITICS | {
    "also", "just", "very", "really", "quite", "too", "even", "still", "only",
    "about", "over", "under", "after", "before", "between", "through", "during",
    "without", "within", "along", "across", "behind", "beyond", "around", "near",
    "up", "down", "out", "off", "away", "back", "here", "where", "when", "why", "how",
    "all", "both", "each", "few", "more", "most", "other", "such", "own", "same",
    "what", "then", "now", "once", "again", "ever", "never", "always", "often",
    "one", "two", "three", "like", "got", "get", "gets", "getting", "make", "made",
}

# Parker (2002) 10-point sonority hierarchy mapped to ARPAbet base symbols:
# 1=voiceless stops, 2=voiceless affricates, 3=voiceless fricatives/aspirate,
# 4=voiced stops, 4.5=voiced affricates, 5=voiced fricatives, 6=nasals,
# 7=laterals, 8=rhotics, 9=glides, 9.3=high vowels, 9.6=mid vowels, 10.0=low vowels.
PARKER_SONORITY: Dict[str, float] = {
    "P": 1.0, "T": 1.0, "K": 1.0,
    "CH": 2.0,
    "F": 3.0, "TH": 3.0, "S": 3.0, "SH": 3.0, "HH": 3.0,
    "B": 4.0, "D": 4.0, "G": 4.0,
    "JH": 4.5,
    "V": 5.0, "DH": 5.0, "Z": 5.0, "ZH": 5.0,
    "M": 6.0, "N": 6.0, "NG": 6.0,
    "L": 7.0,
    "R": 8.0, "ER": 8.5,
    "W": 9.0, "Y": 9.0,
    "IY": 9.3, "IH": 9.3, "UW": 9.3, "UH": 9.3,
    "EY": 9.6, "EH": 9.6, "OW": 9.6, "AH": 9.6, "AO": 9.6,
    "AE": 10.0, "AA": 10.0, "AY": 10.0, "AW": 10.0, "OY": 9.8,
}

# Articulatory feature vectors for weighted phoneme edit distance (Proxy P1 & Hirjee-Brown MIAD):
# (is_vowel, sonority_norm, place_norm, voice_norm)
ARTICULATORY_COORDS: Dict[str, Tuple[float, float, float, float]] = {
    "P": (0.0, 0.10, 0.10, 0.0), "B": (0.0, 0.40, 0.10, 1.0), "M": (0.0, 0.60, 0.10, 1.0),
    "F": (0.0, 0.30, 0.20, 0.0), "V": (0.0, 0.50, 0.20, 1.0),
    "TH": (0.0, 0.30, 0.30, 0.0), "DH": (0.0, 0.50, 0.30, 1.0),
    "T": (0.0, 0.10, 0.40, 0.0), "D": (0.0, 0.40, 0.40, 1.0), "N": (0.0, 0.60, 0.40, 1.0),
    "S": (0.0, 0.30, 0.42, 0.0), "Z": (0.0, 0.50, 0.42, 1.0),
    "L": (0.0, 0.70, 0.45, 1.0), "R": (0.0, 0.80, 0.50, 1.0),
    "SH": (0.0, 0.30, 0.60, 0.0), "ZH": (0.0, 0.50, 0.60, 1.0),
    "CH": (0.0, 0.20, 0.60, 0.0), "JH": (0.0, 0.45, 0.60, 1.0),
    "Y": (0.0, 0.90, 0.65, 1.0), "W": (0.0, 0.90, 0.15, 1.0),
    "K": (0.0, 0.10, 0.80, 0.0), "G": (0.0, 0.40, 0.80, 1.0), "NG": (0.0, 0.60, 0.80, 1.0),
    "HH": (0.0, 0.30, 0.95, 0.0),
    # Vowels: (1.0, height, backness, roundness)
    "IY": (1.0, 0.90, 0.15, 0.0), "IH": (1.0, 0.80, 0.25, 0.0),
    "EY": (1.0, 0.65, 0.20, 0.0), "EH": (1.0, 0.50, 0.25, 0.0),
    "AE": (1.0, 0.20, 0.25, 0.0), "AA": (1.0, 0.15, 0.75, 0.0),
    "AO": (1.0, 0.35, 0.85, 1.0), "OW": (1.0, 0.60, 0.85, 1.0),
    "UH": (1.0, 0.78, 0.80, 1.0), "UW": (1.0, 0.90, 0.85, 1.0),
    "AH": (1.0, 0.45, 0.55, 0.0), "ER": (1.0, 0.55, 0.50, 0.5),
    "AY": (1.0, 0.35, 0.40, 0.0), "AW": (1.0, 0.35, 0.65, 0.8),
    "OY": (1.0, 0.50, 0.60, 0.8),
}


def tokenize_words(text: str) -> List[str]:
    return WORD_RE.findall(text.lower().replace("’", "'").replace("‘", "'"))


def strip_stress(phone: str) -> str:
    return phone.rstrip("012")


@lru_cache(maxsize=32768)
def gru_fallback(clean_word: str) -> Tuple[str, ...]:
    if not clean_word:
        return ("AH0",)
    out = _gru_predict(clean_word)
    return tuple(out) if out else ("AH0",)


class CPBLexicon:
    """Singleton-ready offline linguistic and psychometric resource hub."""

    def __init__(self) -> None:
        self.segmenter = pysbd.Segmenter(language="en", clean=False)

        # 1. CMUdict primary + all variants + phone classes
        self.phone_classes: Dict[str, str] = dict(
            line.split() for line in (CMU_DIR / "cmudict.phones").read_text(encoding="utf-8").splitlines() if line.strip()
        )
        self.cmu_primary: Dict[str, Tuple[str, ...]] = {}
        self.cmu_all: Dict[str, List[Tuple[str, ...]]] = defaultdict(list)
        for line in (CMU_DIR / "cmudict.dict").read_text(encoding="utf-8").splitlines():
            body = line.split("#")[0].strip()
            if not body:
                continue
            raw_key, *phones = body.split()
            word = re.sub(r"\(\d+\)$", "", raw_key)
            pt = tuple(phones)
            if word not in self.cmu_primary:
                self.cmu_primary[word] = pt
            if pt not in self.cmu_all[word]:
                self.cmu_all[word].append(pt)

        # 2. SUBTLEX-US word frequencies
        self.subtlex_wf: Dict[str, float] = {}
        self.subtlex_lg10: Dict[str, float] = {}
        with (ASSETS / "subtlex_us.tsv").open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                w = row["Word"].strip().lower()
                try:
                    self.subtlex_wf[w] = float(row["SUBTLWF"])
                    self.subtlex_lg10[w] = float(row["Lg10WF"])
                except (KeyError, ValueError):
                    continue

        # 3. Reverse stress-stripped ARPAbet -> top frequency English words (for homophones & DP oronyms)
        self.phones_to_words: Dict[Tuple[str, ...], List[str]] = defaultdict(list)
        for w, variants in self.cmu_all.items():
            if not re.fullmatch(r"[a-z]+(?:'[a-z]+)?", w):
                continue
            freq = self.subtlex_wf.get(w, 0.01 if len(w) > 2 else 0.0)
            if freq <= 0.0:
                continue
            for pt in variants[:2]:
                bare = tuple(strip_stress(p) for p in pt)
                if w not in self.phones_to_words[bare]:
                    self.phones_to_words[bare].append(w)
        for bare, wlist in self.phones_to_words.items():
            wlist.sort(key=lambda x: self.subtlex_wf.get(x, 0.01), reverse=True)
            del wlist[6:]

        # 4. Brysbaert concreteness ratings
        self.concreteness: Dict[str, float] = {}
        with (ASSETS / "brysbaert.tsv").open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                self.concreteness[row["Word"].strip().lower()] = float(row["Conc.M"])

        # 5. WordNet 3.1 lemmatizer & polysemy sense counts
        self.wn_exceptions: Dict[str, str] = {}
        self.wn_senses: Dict[str, int] = defaultdict(int)
        self.wn_pos: Dict[str, Set[str]] = defaultdict(set)
        wn_dir = ASSETS / "corpora" / "wordnet"
        for pos, exc_name, idx_name in [
            ("n", "noun.exc", "index.noun"),
            ("v", "verb.exc", "index.verb"),
            ("a", "adj.exc", "index.adj"),
            ("r", "adv.exc", "index.adv"),
        ]:
            for line in (wn_dir / exc_name).read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.strip().split()
                if len(parts) >= 2:
                    self.wn_exceptions.setdefault(parts[0].lower(), parts[1].lower())
            for line in (wn_dir / idx_name).read_text(encoding="utf-8", errors="replace").splitlines():
                if not line or line.startswith(" "):
                    continue
                parts = line.split()
                if len(parts) >= 3 and "_" not in parts[0]:
                    lemma = parts[0].lower()
                    try:
                        syn_cnt = int(parts[2])
                    except ValueError:
                        continue
                    self.wn_senses[lemma] += syn_cnt
                    self.wn_pos[lemma].add(pos)

        # 6. GloVe 840B 100k normalized float32 matrix for fast exact cosines
        vocab_lines = (ASSETS / "glove840b.txt").read_text(encoding="utf-8").splitlines()
        self.glove_word2idx: Dict[str, int] = {w: i for i, w in enumerate(vocab_lines)}
        raw_vecs = np.load(ASSETS / "glove840b.npy").astype(np.float32)
        norms = np.linalg.norm(raw_vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        self.glove_unit = raw_vecs / norms

        # 7. Dead-cliché & AI-slop lexicon (1,337 entries)
        cliche_data = json.loads((ROOT / "cliche_lexicon.json").read_text(encoding="utf-8"))
        self.cliche_phrases: List[str] = [p.lower() for p in cliche_data["entries"]]
        self.slop_stems: Set[str] = {s.lower() for s in cliche_data["single_word_slop_stems"]}
        # Compile fast single-pass multi-phrase regex for exact/inflected dead-cliché scanning
        escaped = [re.escape(p) for p in sorted(self.cliche_phrases, key=len, reverse=True)]
        self.cliche_regex = re.compile(r"\b(?:" + "|".join(escaped) + r")\b", re.IGNORECASE)

        # 8. Bucket 1 PD reference stress-interval distribution (frozen in bucket1.json)
        b1_data = json.loads((ROOT / "bucket1.json").read_text(encoding="utf-8"))
        self.pd25_citation_isi: Dict[int, int] = {int(k): int(v) for k, v in b1_data["summary"]["isi"].items()}
        # Also precompute connected-speech clitic-destressed PD-25 distribution once (read-only diagnostic)
        conn_total: Counter = Counter()
        for p in b1_data["passages"]:
            _, conn_isi = self.measure_phonology(p["text"], clitic_destress=True)
            conn_total.update(conn_isi)
        self.pd25_connected_isi: Dict[int, int] = dict(conn_total)

        # 9. USF-2004 human free-association network (5,019 normed cues, ~72k edges)
        self.usf_graph = nx.Graph()
        self.usf_fsg: Dict[Tuple[str, str], float] = {}
        self.usf_out: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
        self.usf_qss: Dict[str, int] = {}
        self._load_usf()

        # 10. Per-letter SUBTLEX >= 0.5/M common English lemma pools (Task B6 desert weights)
        self.letter_lemma_pools: Dict[str, Set[str]] = {chr(c): set() for c in range(ord("a"), ord("z") + 1)}
        for w, wf in self.subtlex_wf.items():
            if wf >= 0.5 and re.fullmatch(r"[a-z]{2,}", w):
                lem = self.lemmatize(w)
                if lem and "a" <= lem[0] <= "z":
                    self.letter_lemma_pools[lem[0]].add(lem)
        v_s = max(len(self.letter_lemma_pools["s"]), 2)
        self.desert_weights: Dict[str, float] = {}
        self.letter_tiers: Dict[str, int] = {}
        tier1 = set("scpbmadtrf")
        tier2 = set("ghwleinou")
        for ch in self.letter_lemma_pools:
            if ch in tier1:
                self.letter_tiers[ch] = 1
                self.desert_weights[ch] = 1.00
            elif ch in tier2:
                self.letter_tiers[ch] = 2
                self.desert_weights[ch] = 1.35
            else:
                self.letter_tiers[ch] = 3
                v_l = max(len(self.letter_lemma_pools[ch]), 2)
                raw_w = math.log2(v_s) / math.log2(v_l)
                self.desert_weights[ch] = round(min(3.00, max(1.85, raw_w)), 4)

        # Lazy CPU MiniLM encoder
        self._minilm = None

    def _load_usf(self) -> None:
        usf_dir = ASSETS / "corpora" / "usf"
        for shard in sorted(usf_dir.glob("Cue_Target_Pairs.*")):
            lines = [
                ln.strip()
                for ln in shard.read_text(encoding="latin-1", errors="replace").splitlines()
                if ln.strip() and not ln.lstrip().startswith("<")
            ]
            if not lines:
                continue
            reader = csv.DictReader(lines, skipinitialspace=True)
            for row in reader:
                cue = (row.get("CUE") or "").strip().lower()
                tgt = (row.get("TARGET") or "").strip().lower()
                if not cue or not tgt or cue == tgt:
                    continue
                try:
                    fsg = float(row.get("FSG") or 0.0)
                    bsg = float(row.get("BSG") or 0.0)
                    msg = float(row.get("MSG") or 0.0)
                except ValueError:
                    fsg, bsg, msg = 0.0, 0.0, 0.0
                try:
                    qss = int(float(row.get("QSS") or 0))
                    if qss > 0:
                        self.usf_qss[cue] = qss
                except ValueError:
                    pass
                strength = max(fsg, bsg, msg, 0.001)
                self.usf_graph.add_edge(cue, tgt, weight=strength)
                self.usf_fsg[(cue, tgt)] = fsg + 0.5 * msg
                if fsg > 0:
                    self.usf_out[cue].append((tgt, fsg))
        for cue in self.usf_out:
            self.usf_out[cue].sort(key=lambda x: x[1], reverse=True)

    # ------------------------------------------------------------------
    # Lexical & Morphological Helpers
    # ------------------------------------------------------------------
    @lru_cache(maxsize=65536)
    def lemmatize(self, word: str) -> str:
        w = word.lower().strip("'")
        if w in self.wn_exceptions:
            return self.wn_exceptions[w]
        if w in self.wn_senses:
            return w
        for suf, rep in [
            ("ies", "y"), ("ves", "f"), ("es", "e"), ("es", ""),
            ("ed", ""), ("ed", "e"), ("ing", ""), ("ing", "e"),
            ("ly", ""), ("er", ""), ("est", ""), ("s", ""),
        ]:
            if w.endswith(suf) and len(w) - len(suf) + len(rep) >= 2:
                cand = w[: len(w) - len(suf)] + rep
                if cand in self.wn_senses:
                    return cand
                if len(cand) >= 3 and cand[-1] == cand[-2] and cand[:-1] in self.wn_senses:
                    return cand[:-1]
        return w

    def phones_for(self, word: str) -> Tuple[str, ...]:
        w = word.lower().replace("’", "'")
        if w in self.cmu_primary:
            return self.cmu_primary[w]
        clean = re.sub(r"[^a-z]", "", w)
        if clean in self.cmu_primary:
            return self.cmu_primary[clean]
        return gru_fallback(clean)

    def syllable_count(self, word_or_text: str) -> int:
        words = tokenize_words(word_or_text)
        total = 0
        for w in words:
            ph = self.phones_for(w)
            syls = sum(1 for p in ph if p[-1].isdigit())
            total += max(1, syls)
        return total

    def glove_vec(self, word: str) -> Optional[np.ndarray]:
        w = word.lower()
        idx = self.glove_word2idx.get(w)
        if idx is None:
            idx = self.glove_word2idx.get(self.lemmatize(w))
        return self.glove_unit[idx] if idx is not None else None

    def glove_cos(self, w1: str, w2: str) -> Optional[float]:
        v1, v2 = self.glove_vec(w1), self.glove_vec(w2)
        if v1 is None or v2 is None:
            return None
        return float(np.dot(v1, v2))

    def usf_distance(self, w1: str, w2: str) -> int:
        a, b = self.lemmatize(w1.lower()), self.lemmatize(w2.lower())
        for u in (w1.lower(), a):
            for v in (w2.lower(), b):
                if u in self.usf_graph and v in self.usf_graph:
                    try:
                        return int(nx.shortest_path_length(self.usf_graph, u, v))
                    except nx.NetworkXNoPath:
                        return 99
        return 99

    def step_association(self, w1: str, w2: str) -> Tuple[float, float]:
        """Return (usf_1to2hop_prob, glove_cos) for adjacent words in an A2 chain."""
        a, b = w1.lower(), w2.lower()
        la, lb = self.lemmatize(a), self.lemmatize(b)
        direct = max(
            self.usf_fsg.get((a, b), 0.0),
            self.usf_fsg.get((la, lb), 0.0),
            self.usf_fsg.get((b, a), 0.0) * 0.7,
            self.usf_fsg.get((lb, la), 0.0) * 0.7,
        )
        two_hop = 0.0
        for mid, p1 in self.usf_out.get(a, [])[:25] + self.usf_out.get(la, [])[:25]:
            p2 = max(self.usf_fsg.get((mid, b), 0.0), self.usf_fsg.get((mid, lb), 0.0))
            if p2 > 0:
                two_hop = max(two_hop, math.sqrt(p1 * p2))
        usf_p = min(1.0, direct + 0.5 * two_hop)
        g_cos = self.glove_cos(a, b)
        if g_cos is None:
            g_cos = 0.25 if usf_p > 0.01 else 0.05
        return usf_p, float(g_cos)

    def encode_minilm(self, text: str) -> np.ndarray:
        import torch
        if self._minilm is None:
            from transformers import AutoModel, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(MINILM, local_files_only=True)
            net = AutoModel.from_pretrained(MINILM, local_files_only=True, use_safetensors=True).cpu().eval()
            self._minilm = tok, net
        tok, net = self._minilm
        inputs = tok(text, truncation=True, max_length=256, return_tensors="pt")
        with torch.inference_mode():
            vector = net(**inputs).last_hidden_state.mean(dim=1)
            return torch.nn.functional.normalize(vector, dim=1)[0].numpy()

    def is_obstruent(self, phone: str) -> bool:
        return self.phone_classes.get(strip_stress(phone)) in {"stop", "affricate", "fricative", "aspirate"}

    def boundary_collision(self, a: Sequence[str], b: Sequence[str]) -> bool:
        left = len(list(takewhile(self.is_obstruent, reversed(a))))
        right = len(list(takewhile(self.is_obstruent, b)))
        a_last_base = strip_stress(a[-1])
        b_first_base = strip_stress(b[0])
        return (
            left + right >= 3
            or (a_last_base == b_first_base and self.phone_classes.get(b_first_base) in {"stop", "affricate"})
            or (a[-1][-1] in "12" and b[0][-1] in "12" and a_last_base == b_first_base)
        )

    def measure_phonology(self, text: str, clitic_destress: bool = False) -> Tuple[Counter, Counter]:
        """Exact phonological extraction.
        When clitic_destress=False, matches the frozen bucket1.json reference distribution.
        When clitic_destress=True, destresses closed-class function clitics and uses primary stress '1'
        on content words (diagnosing the 32.95% vs ~82% connected-speech stress discrepancy).
        """
        counts: Counter = Counter()
        isi: Counter = Counter()
        for sentence in self.segmenter.segment(text):
            for clause in re.split(r"[,;:!?—]|--", sentence):
                words = tokenize_words(clause)
                seq: List[Tuple[str, ...]] = []
                for w in words:
                    phones = self.cmu_primary.get(w)
                    counts["glove_hits"] += int(w in self.glove_word2idx)
                    if not phones:
                        counts["fallback"] += 1
                        phones = gru_fallback(w.replace("'", ""))
                    seq.append(phones)
                counts["tokens"] += len(seq)
                for a, b in pairwise(seq):
                    counts["boundaries"] += 1
                    counts["collisions"] += int(self.boundary_collision(a, b))

                stress: List[str] = []
                for w, phones in zip(words, seq):
                    is_clitic = clitic_destress and (w in CLOSED_CLASS_CLITICS)
                    for p in phones:
                        if p[-1].isdigit():
                            if is_clitic:
                                stress.append("0")
                            elif clitic_destress:
                                # Connected-speech pitch accent tracks primary lexical stress ('1')
                                stress.append("1" if p[-1] == "1" else "0")
                            else:
                                stress.append(p[-1])
                peaks = [i for i, s in enumerate(stress) if s != "0"]
                gaps = [b - a - 1 for a, b in pairwise(peaks)]
                isi.update(gaps)
                counts["triples"] += sum(a == b == 0 for a, b in pairwise(gaps))
                counts["troughs"] += sum(g >= 5 for g in gaps)
        return counts, isi

    def score_pes(self, text: str, clitic_destress: bool = False) -> Dict[str, float]:
        """Compute full Composite Phonological Euphony Score (PES in [0, 100], Task B2)."""
        counts, isi = self.measure_phonology(text, clitic_destress=clitic_destress)
        words = tokenize_words(text)
        if not words:
            return {
                "pes": 0.0, "b_flow": 0.0, "s_wave": 0.0, "r_cadence": 0.0, "e_echo": 0.0,
                "mean_sonority": 0.0, "isi_1_3": 0.0, "allit_bursts": 0,
            }

        # 1. B_flow (weight 0.30)
        b_flow = 100.0 * (1.0 - counts["collisions"] / max(1, counts["boundaries"]))

        # 2. S_wave (weight 0.25): Parker (2002) 10-point sonority target band [5.4, 6.6], extremity penalty outside [5.0, 7.0]
        son_seq: List[float] = []
        for w in words:
            for p in self.phones_for(w):
                son_seq.append(PARKER_SONORITY.get(strip_stress(p), 5.0))
        mean_son = float(np.mean(son_seq)) if son_seq else 5.5
        # Smooth contour transitions (reward gentle wave rises/falls over harsh flat or jagged jumps)
        diffs = [abs(b - a) for a, b in pairwise(son_seq)] if len(son_seq) > 1 else [2.5]
        mean_jump = float(np.mean(diffs))
        band_dist = 0.0
        if mean_son < 5.4:
            band_dist = 5.4 - mean_son
        elif mean_son > 6.6:
            band_dist = mean_son - 6.6
        extremity_pen = 0.0
        if mean_son < 5.0:
            extremity_pen = (5.0 - mean_son) * 35.0
        elif mean_son > 7.0:
            extremity_pen = (mean_son - 7.0) * 35.0
        jump_pen = max(0.0, abs(mean_jump - 3.6) - 0.8) * 10.0
        s_wave = float(np.clip(100.0 - band_dist * 32.0 - extremity_pen - jump_pen, 0.0, 100.0))

        # 3. R_cadence (weight 0.25): 1 - JSD against PD-25 reference, minus triple stress clashes and >=5 troughs
        ref_isi = self.pd25_connected_isi if clitic_destress else self.pd25_citation_isi
        total_gaps = sum(isi.values())
        if total_gaps > 0:
            keys = sorted(set(ref_isi.keys()) | set(isi.keys()))
            jsd_sq = float(
                jensenshannon(
                    [isi.get(k, 0) + 1e-6 for k in keys],
                    [ref_isi.get(k, 0) + 1e-6 for k in keys],
                    base=2,
                )
                ** 2
            )
            clash_rate = counts["triples"] / max(1, total_gaps)
            trough_rate = counts["troughs"] / max(1, total_gaps)
            r_cadence = float(np.clip(100.0 * (1.0 - jsd_sq) - 30.0 * clash_rate - 45.0 * trough_rate, 0.0, 100.0))
            isi_1_3 = sum(isi.get(k, 0) for k in (1, 2, 3)) / total_gaps
        else:
            r_cadence = 40.0
            isi_1_3 = 0.0

        # 4. E_echo (weight 0.20): sliding 5-content-word window stressed-vowel chime & medial/coda consonance
        # minus -15 pt tongue-twister penalty when >=3/5 content words share initial stressed onset consonant
        content_words = [w for w in words if w not in CLOSED_CLASS_CLITICS and len(w) >= 2]
        w_feats = []
        for cw in content_words:
            ph = self.phones_for(cw)
            stressed_vowels = {strip_stress(p) for p in ph if p[-1] in "12"}
            if not stressed_vowels:
                stressed_vowels = {strip_stress(p) for p in ph if p[-1].isdigit()}
            onset = strip_stress(ph[0]) if ph and not ph[0][-1].isdigit() else ""
            non_init_cons = {strip_stress(p) for p in ph[1:] if not p[-1].isdigit()}
            w_feats.append((cw, onset, stressed_vowels, non_init_cons))

        chime_windows = 0
        allit_bursts = 0
        n_win = max(1, len(w_feats) - 4)
        if len(w_feats) < 5 and w_feats:
            windows = [w_feats]
            n_win = 1
        else:
            windows = [w_feats[i : i + 5] for i in range(len(w_feats) - 4)]

        chime_score_acc = 0.0
        for win in windows:
            distinct_lemmas = {self.lemmatize(x[0]) for x in win}
            if len(distinct_lemmas) < 2:
                continue
            v_counter: Counter = Counter()
            c_counter: Counter = Counter()
            onset_counter: Counter = Counter()
            for _, ons, sv, nic in win:
                if ons:
                    onset_counter[ons] += 1
                for v in sv:
                    v_counter[v] += 1
                for c in nic:
                    c_counter[c] += 1
            has_assonance = any(cnt >= 2 for cnt in v_counter.values())
            has_consonance = any(cnt >= 2 for cnt in c_counter.values())
            if has_assonance or has_consonance:
                chime_windows += 1
                chime_score_acc += (0.6 if has_assonance else 0.0) + (0.5 if has_consonance else 0.0)
            if any(cnt >= 3 for cnt in onset_counter.values()):
                allit_bursts += 1

        raw_chime = min(100.0, 38.0 + 62.0 * min(1.0, chime_score_acc / max(1.0, n_win * 0.75)))
        burst_ratio = allit_bursts / max(1, n_win)
        allit_penalty = 15.0 * min(3.0, allit_bursts if burst_ratio > 0.15 else (1.0 if allit_bursts > 0 else 0.0))
        e_echo = float(np.clip(raw_chime - allit_penalty, 0.0, 100.0))

        pes = 0.30 * b_flow + 0.25 * s_wave + 0.25 * r_cadence + 0.20 * e_echo
        return {
            "pes": round(float(pes), 3),
            "b_flow": round(float(b_flow), 3),
            "s_wave": round(float(s_wave), 3),
            "r_cadence": round(float(r_cadence), 3),
            "e_echo": round(float(e_echo), 3),
            "mean_sonority": round(mean_son, 3),
            "isi_1_3": round(float(isi_1_3), 4),
            "allit_bursts": int(allit_bursts),
            "allit_burst_rate": round(float(burst_ratio), 4),
            "boundaries": int(counts["boundaries"]),
            "collisions": int(counts["collisions"]),
        }

    # ------------------------------------------------------------------
    # Articulatory Phoneme Distance (P1) & Multi-Syllabic Slant Rhyme (MIAD)
    # ------------------------------------------------------------------
    def phone_dist(self, p1: str, p2: str) -> float:
        b1, b2 = strip_stress(p1), strip_stress(p2)
        if b1 == b2:
            return 0.0
        c1 = ARTICULATORY_COORDS.get(b1, (0.5, 0.5, 0.5, 0.5))
        c2 = ARTICULATORY_COORDS.get(b2, (0.5, 0.5, 0.5, 0.5))
        if c1[0] != c2[0]:
            return 1.25  # vowel vs consonant mismatch
        return float(np.linalg.norm(np.subtract(c1[1:], c2[1:])))

    def phonetic_edit_distance(self, span_a: str, span_b: str) -> float:
        """Normalized articulatory ARPAbet Levenshtein distance in [0, 1.5] (Proxy P1)."""
        pa = [strip_stress(p) for w in tokenize_words(span_a) for p in self.phones_for(w)]
        pb = [strip_stress(p) for w in tokenize_words(span_b) for p in self.phones_for(w)]
        if not pa or not pb:
            return 1.0
        m, n = len(pa), len(pb)
        dp = np.zeros((m + 1, n + 1), dtype=np.float32)
        for i in range(1, m + 1):
            dp[i, 0] = i * 0.75
        for j in range(1, n + 1):
            dp[0, j] = j * 0.75
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                cost = self.phone_dist(pa[i - 1], pb[j - 1])
                dp[i, j] = min(dp[i - 1, j] + 0.75, dp[i, j - 1] + 0.75, dp[i - 1, j - 1] + cost)
        return float(dp[m, n] / max(m, n))

    def score_miad(self, text: str) -> Dict[str, float]:
        """Hirjee-Brown Smith-Waterman Multi-Syllabic Internal Assonance Density (Task B3c).
        Awards credit strictly to >=2-syllable internal / cross-line vowel-coda chains;
        isolated 1-syllable end-rhymes receive 0.0 credit.
        """
        lines = [ln.strip() for ln in re.split(r"[\n/]+", text) if ln.strip()]
        if len(lines) == 1:
            clauses = [c.strip() for c in re.split(r"[,;—]+", text) if c.strip()]
            if len(clauses) >= 2:
                mid = len(clauses) // 2
                lines = [" ".join(clauses[:mid]), " ".join(clauses[mid:])]

        # Extract syllable nuclei + coda tuples along with word index and line-end flag
        syls: List[Tuple[str, Tuple[str, ...], str, bool]] = []
        for li, ln in enumerate(lines):
            lwords = tokenize_words(ln)
            for wi, w in enumerate(lwords):
                is_end = wi == len(lwords) - 1
                ph = self.phones_for(w)
                cur_vowel = None
                cur_coda: List[str] = []
                w_syls = []
                for p in ph:
                    if p[-1].isdigit():
                        if cur_vowel is not None:
                            w_syls.append((cur_vowel, tuple(cur_coda)))
                        cur_vowel = strip_stress(p)
                        cur_coda = []
                    elif cur_vowel is not None:
                        cur_coda.append(strip_stress(p))
                if cur_vowel is not None:
                    w_syls.append((cur_vowel, tuple(cur_coda)))
                for si, (v, coda) in enumerate(w_syls):
                    syls.append((v, coda, self.lemmatize(w), is_end and si == len(w_syls) - 1))

        n = len(syls)
        if n < 4:
            return {"miad": 0.0, "multi_chains": 0, "syllables": n, "isochrony": 0.0}

        def syl_sim(s1: Tuple[str, Tuple[str, ...], str, bool], s2: Tuple[str, Tuple[str, ...], str, bool]) -> float:
            if s1[2] == s2[2]:
                return -1.0  # identical word repetition is not rhyme
            v_dist = self.phone_dist(s1[0], s2[0])
            if v_dist > 0.28:
                return -0.6
            v_score = 1.0 - 2.2 * v_dist
            if s1[1] and s2[1]:
                c_dist = self.phone_dist(s1[1][-1], s2[1][-1])
                c_score = max(0.0, 0.45 - c_dist * 0.5)
            else:
                c_score = 0.15 if (not s1[1] and not s2[1]) else 0.0
            return v_score + c_score

        # Find non-overlapping >=2-syllable local alignments (gap >= 2 syllables between i and j)
        multi_chains = 0
        aligned_syl_score = 0.0
        used_pairs: Set[Tuple[int, int]] = set()
        for i in range(n - 1):
            for j in range(i + 2, n - 1):
                if (i, j) in used_pairs:
                    continue
                sim0 = syl_sim(syls[i], syls[j])
                sim1 = syl_sim(syls[i + 1], syls[j + 1])
                if sim0 >= 0.65 and sim1 >= 0.65:
                    chain_len = 2
                    chain_sum = sim0 + sim1
                    used_pairs.add((i, j))
                    used_pairs.add((i + 1, j + 1))
                    if i + 2 < j and j + 2 < n:
                        sim2 = syl_sim(syls[i + 2], syls[j + 2])
                        if sim2 >= 0.65:
                            chain_len = 3
                            chain_sum += sim2
                            used_pairs.add((i + 2, j + 2))
                    multi_chains += 1
                    aligned_syl_score += chain_sum * (1.25 if chain_len >= 3 else 1.0)

        # Cadence isochrony across lines
        if len(lines) >= 2:
            bar_syls = [max(1, self.syllable_count(ln)) for ln in lines[:2]]
            isochrony = 1.0 - abs(bar_syls[0] - bar_syls[1]) / max(bar_syls[0], bar_syls[1], 8)
        else:
            isochrony = 0.65

        miad = float(np.clip(100.0 * min(1.0, aligned_syl_score / max(3.5, n * 0.28)), 0.0, 100.0))
        return {
            "miad": round(miad, 3),
            "multi_chains": int(multi_chains),
            "syllables": int(n),
            "isochrony": round(float(np.clip(isochrony, 0.0, 1.0)), 3),
        }

    # ------------------------------------------------------------------
    # ARPAbet Homophone & Cross-Word Oronym Lattice Expansion
    # ------------------------------------------------------------------
    def expand_phonetic_lattice(self, text: str, max_candidates: int = 8) -> List[str]:
        """Decode top-M grammatical homophone and 1-to-3-word cross-boundary oronym resyllabifications.
        """
        words = tokenize_words(text)
        if not words:
            return [text]

        skip_trivial_single = {"i", "a", "an", "the", "in", "on", "at", "of", "and", "or", "is", "it", "as", "my", "me"}
        allowed_short = {"a", "an", "am", "i", "i'm", "in", "on", "no", "hi", "bi", "by", "to", "do", "so", "be", "we", "he"}

        def valid_piece(piece: str, min_wf: float = 1.2) -> bool:
            if piece in allowed_short:
                return True
            if len(piece) <= 2:
                return self.subtlex_wf.get(piece, 0.0) >= 25.0
            return self.subtlex_wf.get(piece, 0.0) >= min_wf or piece in self.wn_senses

        word_phones = [[strip_stress(p) for p in self.phones_for(w)] for w in words]
        candidates: List[Tuple[float, str]] = []

        # A. Single-word exact homophone substitutions (skipping trivial pronoun/article noise like I->eye)
        for i, (w, bp) in enumerate(zip(words, word_phones)):
            if w in skip_trivial_single:
                continue
            alts = [alt for alt in self.phones_to_words.get(tuple(bp), []) if alt != w and valid_piece(alt, 0.3)]
            for alt in alts[:2]:
                new_words = list(words)
                new_words[i] = alt
                score = math.log10(self.subtlex_wf.get(alt, 0.2) + 0.2) + 1.2
                candidates.append((score, " ".join(new_words)))

        # B. Cross-word 1->2, 1->3, and 2->1, 2->2 ARPAbet resyllabifications (DP split/merge)
        for i in range(len(words)):
            # Merge 2 adjacent words -> 1 word or re-split 2 adjacent words -> 2 different words
            if i + 1 < len(words):
                span2 = tuple(word_phones[i] + word_phones[i + 1])
                orig2 = (words[i], words[i + 1])
                for merged in self.phones_to_words.get(span2, [])[:2]:
                    if merged not in orig2 and valid_piece(merged, 0.4):
                        nw = words[:i] + [merged] + words[i + 2 :]
                        sc = math.log10(self.subtlex_wf.get(merged, 0.2) + 0.2) + 1.0
                        candidates.append((sc, " ".join(nw)))
                for split_pt in range(1, len(span2)):
                    left_w = [x for x in self.phones_to_words.get(span2[:split_pt], []) if valid_piece(x, 1.5)]
                    right_w = [x for x in self.phones_to_words.get(span2[split_pt:], []) if valid_piece(x, 1.5)]
                    if left_w and right_w:
                        pair = (left_w[0], right_w[0])
                        if pair != orig2:
                            sc = 0.5 * (
                                math.log10(self.subtlex_wf.get(pair[0], 0.2) + 0.2)
                                + math.log10(self.subtlex_wf.get(pair[1], 0.2) + 0.2)
                            )
                            nw = words[:i] + [pair[0], pair[1]] + words[i + 2 :]
                            candidates.append((sc, " ".join(nw)))

            # Split one word across a phonetic boundary.
            if words[i] not in CLOSED_CLASS_CLITICS:
                span1 = tuple(word_phones[i])
                if len(span1) >= 4:
                    for s1 in range(1, len(span1)):
                        lw = [x for x in self.phones_to_words.get(span1[:s1], []) if valid_piece(x, 1.5)]
                        rw = [x for x in self.phones_to_words.get(span1[s1:], []) if valid_piece(x, 1.5)]
                        if lw and rw:
                            sc = 0.5 * (
                                math.log10(self.subtlex_wf.get(lw[0], 0.2) + 0.2)
                                + math.log10(self.subtlex_wf.get(rw[0], 0.2) + 0.2)
                            ) + 0.3
                            nw = words[:i] + [lw[0], rw[0]] + words[i + 1 :]
                            candidates.append((sc, " ".join(nw)))
                    if len(span1) >= 5:
                        for s1 in range(1, len(span1) - 2):
                            w_a = [x for x in self.phones_to_words.get(span1[:s1], []) if valid_piece(x, 2.5)]
                            if not w_a:
                                continue
                            for s2 in range(s1 + 1, len(span1)):
                                w_b = [x for x in self.phones_to_words.get(span1[s1:s2], []) if valid_piece(x, 2.5)]
                                w_c = [x for x in self.phones_to_words.get(span1[s2:], []) if valid_piece(x, 2.5)]
                                if w_b and w_c:
                                    sc = (
                                        math.log10(self.subtlex_wf.get(w_a[0], 0.2) + 0.2)
                                        + math.log10(self.subtlex_wf.get(w_b[0], 0.2) + 0.2)
                                        + math.log10(self.subtlex_wf.get(w_c[0], 0.2) + 0.2)
                                    ) / 3.0
                                    nw = words[:i] + [w_a[0], w_b[0], w_c[0]] + words[i + 1 :]
                                    candidates.append((sc, " ".join(nw)))

        candidates.sort(key=lambda x: x[0], reverse=True)
        out = [text]
        seen = {" ".join(words)}
        for _, cand in candidates:
            if cand not in seen:
                seen.add(cand)
                out.append(cand)
            if len(out) >= max_candidates:
                break
        return out


_LEXICON_SINGLETON: Optional[CPBLexicon] = None


def get_lexicon() -> CPBLexicon:
    global _LEXICON_SINGLETON
    if _LEXICON_SINGLETON is None:
        _LEXICON_SINGLETON = CPBLexicon()
    return _LEXICON_SINGLETON


if __name__ == "__main__":
    lex = get_lexicon()
    print(
        f"Loaded CMU={len(lex.cmu_primary):,}, SUBTLEX={len(lex.subtlex_wf):,}, "
        f"WN_lemmas={len(lex.wn_senses):,}, USF_nodes={lex.usf_graph.number_of_nodes():,}, "
        f"USF_edges={lex.usf_graph.number_of_edges():,}, Cliches={len(lex.cliche_phrases):,}"
    )
    print("PD-25 citation ISI 1..3:", sum(lex.pd25_citation_isi.get(i, 0) for i in (1, 2, 3)) / sum(lex.pd25_citation_isi.values()))
    print("PD-25 connected ISI 1..3:", sum(lex.pd25_connected_isi.get(i, 0) for i in (1, 2, 3)) / sum(lex.pd25_connected_isi.values()))
    for sample in ["The orchard lost a pear", "A quiet night shift", "A nice seat"]:
        print("Lattice:", sample, "->", lex.expand_phonetic_lattice(sample, 5))
