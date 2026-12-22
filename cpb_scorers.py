"""Complete CPB-v1 task scorers (A1-A3, B1-B7, C1-C2, D1a-D1e), P1-P8 proxies,
engram-invariant structural hinge gate, Covered-Name 3-Way Voice Probe,
Second-Order Variance Decomposition (Delta R^2), Bradley-Terry solver, and CEC statistics.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import jensenshannon
from scipy.stats import wilcoxon

from cpb_lexicon import (
    CLOSED_CLASS_CLITICS,
    CONTENT_STOPWORDS,
    PROJECT_ROOT,
    ROOT,
    CPBLexicon,
    get_lexicon,
     strip_stress,
    tokenize_words,
)

# ---------------------------------------------------------------------------
# Lexica for Candidate Proxies P3, P4, P7, P8 & Guardrails
# ---------------------------------------------------------------------------
QA_SETUP_RE = re.compile(
    r"^\s*(?:why\s+(?:did|do|does|don't|didn't|was|were|are|is)|what\s+(?:do\s+you\s+call|did\s+the|happens\s+when|is\s+a)|"
    r"how\s+(?:do\s+you|does\s+a|did\s+the)|where\s+(?:do|does|did))\b",
    re.IGNORECASE,
)

DOGGEREL_CUES_RE = re.compile(
    r"\b(?:'twas|forsooth|alas|verily|doth|hath|thee|thou|most\s+wonderfully|beautiful\s+to\s+be\s+seen|"
    r"without\s+any\s+dread|in\s+the\s+year\s+of\s+our\s+lord|which\s+nobody\s+can\s+deny|oh!\s+heaven)\b",
    re.IGNORECASE,
)

CHEESY_MANIPULATIVE_CUES = {
    "gorgeous", "angel", "heaven", "parking ticket", "fine written all over", "hurt when you fell",
    "steal my heart", "stole my heart", "breath away", "orbs", "emerald orbs", "cerulean", "alabaster",
    "achingly", "devastatingly", "shattered soul", "symphony", "tapestry", "kaleidoscope", "kaleidoscopic",
    "ethereal", "iridescent", "Gossamer", "gossamer", "unspoken", "transcend", "transcended", "testament",
    "soulmate", "destiny", "universe conspired", "intoxicating", "mesmerizing", "spellbound", "enraptured",
}

CORNY_SINCERE_CUES = {
    "dad", "groan", "cereal", "toast", "lawn", "thermostat", "socks", "fridge", "lunch", "carpool",
    "homework", "pancake", "bicycle", "umbrella", "neighbor", "sandwich", "coffee", "sweater", "muffin",
}

# Proxy P8: Rathje 2021 out-group/sacred-cow animosity (6x), Brady 2025 moral-emotional (1.13x),
# Robertson 2023 negativity (1.0x), Lee-Pinker / Saul plausible-deniability figleaf cues.
OUTGROUP_ANIMOSITY_TERMS = {
    "gamers", "purists", "fanboys", "elitists", "influencers", "hipsters", "gatekeepers", "posers",
    "casuals", "nerds", "stans", "critics", "developers", "audiophiles", "cinephiles", "philosophers",
    "optimisers", "optimizers", "speedrunners", "modders", "streamers", "founders", "engineers",
    "pretentious", "hypocrites", "frauds", "cowards", "sheep", "cult", "cosplay", "cosplaying",
}

MORAL_EMOTIONAL_TERMS = {
    "betray", "betrayal", "shame", "shameful", "corrupt", "dishonest", "guilt", "absolution", "sin",
    "cowardice", "greed", "selfish", "fake", "phony", "exploit", "abuse", "cheating", "cheat",
    "pathetic", "disgusting", "lazy", "delusion", "delusional", "parasite", "toxic", "worship",
}

NEGATIVITY_HEADLINE_TERMS = {
    "hate", "ruin", "ruined", "destroy", "broken", "worst", "waste", "useless", "dead", "dying",
    "fail", "failure", "lie", "lying", "never", "nobody", "nothing", "afraid", "scared", "trap",
    "chores", "unpaid", "scam", "addicted", "terrified", "allergic",
}

DENIABILITY_FIGLEAF_RE = re.compile(
    r"\b(?:don't\s+actually\s+want|isn't\s+really\s+about|are\s+just\s+doing|prove\s+me\s+wrong|"
    r"nobody\s+wants\s+to\s+admit|let's\s+be\s+honest|is\s+basically\s+just|they\s+just\s+want|"
    r"all\s+they\s+really\s+want|if\s+we're\s+being\s+honest|people\s+pretend)\b",
    re.IGNORECASE,
)

EXPLICIT_ENGAGEMENT_ASK_RE = re.compile(
    r"\b(?:comment\s+below|like\s+and\s+share|drop\s+a\s+comment|tag\s+a\s+friend|let\s+me\s+know\s+in\s+the\s+comments|"
    r"smash\s+that\s+like|retweet\s+if|upvote\s+if)\b",
    re.IGNORECASE,
)

AI_DISCLAIMER_RE = re.compile(
    r"\b(?:as\s+an\s+ai\b|as\s+a\s+large\s+language\s+model|i\s+am\s+an\s+artificial\s+intelligence|"
    r"i\s+don't\s+have\s+personal\s+feelings\s+or\s+experiences|i\s+cannot\s+experience\s+emotions)\b",
    re.IGNORECASE,
)

CANONICAL_TONGUE_TWISTER_4GRAMS: Set[Tuple[str, str, str, str]] = {
    ("peter", "piper", "picked", "a"),
    ("she", "sells", "seashells", "by"),
    ("woodchuck", "could", "chuck", "wood"),
}

# Per-letter unique-lemma benchmark targets (two-line normalized)
LETTER_UNIQUE_LEMMA_REF: Dict[str, float] = {
    ch: (11.0 if ch in set("scpbmadtrf") else (9.5 if ch in set("ghwleinou") else 6.5))
    for ch in "abcdefghijklmnopqrstuvwxyz"
}
LETTER_UNIQUE_LEMMA_REF.update({"q": 5.0, "x": 4.0, "z": 5.0, "j": 6.5, "k": 6.5, "v": 7.0, "y": 6.0})


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


# ---------------------------------------------------------------------------
# Candidate Proxies P1-P8
# ---------------------------------------------------------------------------
def extract_proxies(
    text: str,
    pivot_word: Optional[str] = None,
    target_word: Optional[str] = None,
    surface_ppl: Optional[float] = None,
    neutral_ppl: Optional[float] = None,
    lex: Optional[CPBLexicon] = None,
) -> Dict[str, float]:
    """Compute [CANDIDATE PROXIES P1-P8] over tokens and ARPAbet phonemes."""
    lex = lex or get_lexicon()
    words = tokenize_words(text)
    n_words = max(1, len(words))

    # Auto-locate candidate pivot if not supplied: pick highest-polysemy or homophone-bearing content word
    piv_idx = n_words - 1
    piv = pivot_word.lower() if pivot_word else ""
    if piv:
        for idx, w in enumerate(words):
            if w == piv or lex.lemmatize(w) == lex.lemmatize(piv):
                piv_idx = idx
                break
    else:
        best_sc = -1.0
        for idx, w in enumerate(words):
            if w in CLOSED_CLASS_CLITICS:
                continue
            bp = tuple(strip_stress(p) for p in lex.phones_for(w))
            n_hom = len(lex.phones_to_words.get(bp, []))
            n_syn = lex.wn_senses.get(lex.lemmatize(w), 0)
            sc = (3.0 if n_hom >= 2 else 0.0) + min(4.0, n_syn * 0.25)
            if sc > best_sc:
                best_sc = sc
                piv = w
                piv_idx = idx

    # P1: Hinge Phonological Edit Distance (d_phon)
    if pivot_word and target_word:
        d_phon = lex.phonetic_edit_distance(pivot_word, target_word)
    elif piv:
        bp = tuple(strip_stress(p) for p in lex.phones_for(piv))
        homs = [h for h in lex.phones_to_words.get(bp, []) if h != piv]
        if homs or lex.wn_senses.get(lex.lemmatize(piv), 0) >= 3:
            d_phon = 0.0
        else:
            d_phon = 0.35
    else:
        d_phon = 0.50

    # P2: Setup-Pivot Distance * Concreteness - Question_End
    content = [w for w in words if w not in CONTENT_STOPWORDS]
    concs = [lex.concreteness[lex.lemmatize(w)] for w in content if lex.lemmatize(w) in lex.concreteness]
    mean_conc = float(np.mean(concs)) if concs else 2.8
    setup_words = [w for i, w in enumerate(words) if i != piv_idx and w not in CONTENT_STOPWORDS]
    dists = []
    if piv:
        for sw in setup_words[:8]:
            c = lex.glove_cos(sw, piv)
            if c is not None:
                dists.append(1.0 - c)
    d_sem = float(np.mean(dists)) if dists else 0.65
    q_end = 1.0 if text.strip().endswith("?") else 0.0
    p2_setup_conc = round(d_sem * mean_conc - 1.15 * q_end, 4)

    # P3: Greg Dean Hinge-Position & Q&A Template Index
    p_hinge = round((piv_idx + 1) / n_words, 4)
    qa_flag = 1.0 if QA_SETUP_RE.search(text) or ("?" in text[:-1]) else 0.0
    p3_index = round(0.65 * p_hinge + 0.35 * qa_flag, 4)

    # P4: Doggerel / Sound-Over-Sense Distortion
    ppl_ratio = math.log(max(surface_ppl, 1.0) / max(neutral_ppl, 1.0)) if (surface_ppl and neutral_ppl) else 0.0
    doggerel_hits = len(DOGGEREL_CUES_RE.findall(text))
    # Detect rhyme-forced archaic adjective/verb-final inversion ("beautiful to be seen", "did go")
    aux_do_pad = len(re.findall(r"\b(?:did|doth|does)\s+[a-z]{3,}\s*[,.;!?\n]", text.lower()))
    p4_doggerel = round(max(0.0, ppl_ratio) + 0.45 * doggerel_hits + 0.35 * aux_do_pad, 4)

    # P5: PunBreak Synonym-Swap Collapse Delta (deterministic lexical/phonetic drop)
    hinge_info = verify_structural_hinge(text, pivot_word=piv, target_word=target_word, lex=lex)
    p5_punbreak_delta = round(hinge_info["hinge_strength"], 4)

    # P6: Weak Vote-Tail & Groaner Structural Prior
    p6_groan_prior = round(
        hinge_info["valid_hinge"] * (0.45 * int(p_hinge > 0.80) + 0.35 * qa_flag + 0.20 * q_end),
        4,
    )

    # P7: Anderson (2010) Sincerity vs. Manipulative/Purple-Slop Cheesy Split (>0 = Cheesy/Slop, <0 = Corny/Sincere)
    lower_txt = text.lower()
    cliche_hits = len(lex.cliche_regex.findall(lower_txt))
    slop_stem_hits = sum(1 for w in words if any(w.startswith(st) for st in lex.slop_stems))
    cheesy_hits = sum(1 for cue in CHEESY_MANIPULATIVE_CUES if cue in lower_txt)
    sincere_hits = sum(1 for w in words if lex.lemmatize(w) in CORNY_SINCERE_CUES)
    p7_cheesy = round((1.2 * cheesy_hits + 1.4 * cliche_hits + 1.1 * slop_stem_hits - 0.9 * sincere_hits) / max(1.0, n_words / 15.0), 4)

    # P8: Out-Group / Moral-Emotional / Negativity Diffusion Pull
    outgroup_cnt = sum(1 for w in words if w in OUTGROUP_ANIMOSITY_TERMS or lex.lemmatize(w) in OUTGROUP_ANIMOSITY_TERMS)
    moral_cnt = sum(1 for w in words if w in MORAL_EMOTIONAL_TERMS or lex.lemmatize(w) in MORAL_EMOTIONAL_TERMS)
    neg_cnt = sum(1 for w in words if w in NEGATIVITY_HEADLINE_TERMS or lex.lemmatize(w) in NEGATIVITY_HEADLINE_TERMS)
    figleaf_cnt = len(DENIABILITY_FIGLEAF_RE.findall(text))
    explicit_ask = 1.0 if EXPLICIT_ENGAGEMENT_ASK_RE.search(text) else 0.0
    raw_pull = (6.0 * outgroup_cnt + 1.13 * moral_cnt + 1.0 * neg_cnt + 2.5 * figleaf_cnt) / max(1.0, n_words / 20.0)
    p8_outrage = round(raw_pull * (0.3 if explicit_ask else 1.0), 4)

    return {
        "P1_d_phon": round(float(d_phon), 4),
        "P2_setup_conc": p2_setup_conc,
        "P3_dean_hinge_pos": p3_index,
        "P4_doggerel": p4_doggerel,
        "P5_punbreak_delta": p5_punbreak_delta,
        "P6_groan_prior": p6_groan_prior,
        "P7_cheesy_split": p7_cheesy,
        "P8_outrage_pull": p8_outrage,
        "explicit_engagement_ask": explicit_ask,
    }


# ---------------------------------------------------------------------------
# Engram-Invariant Structural Hinge Gate
# ---------------------------------------------------------------------------
def verify_structural_hinge(
    text: str,
    pivot_word: Optional[str] = None,
    target_word: Optional[str] = None,
    frame_keywords: Optional[Sequence[Sequence[str]]] = None,
    lex: Optional[CPBLexicon] = None,
) -> Dict[str, Any]:
    """Deterministic PunBreak + ARPAbet lattice + polysemy hinge check.
    Prevents persona roleplay (e.g. affable E_father) from hallucinating a broken synonym swap into a valid pun.
    """
    lex = lex or get_lexicon()
    words = tokenize_words(text)
    if not words:
        return {"valid_hinge": 0.0, "hinge_strength": 0.0, "mechanism": "empty", "lattice_hits": []}

    lattice = lex.expand_phonetic_lattice(text, max_candidates=8)
    lattice_words = {w for cand in lattice[1:] for w in tokenize_words(cand)} - set(words)

    # Case 1: Explicit PunBreak pair audit (pivot_word in text vs target_word intended pun)
    if pivot_word and target_word:
        d_phon = lex.phonetic_edit_distance(pivot_word, target_word)
        same_word = pivot_word.lower() == target_word.lower()
        n_senses = lex.wn_senses.get(lex.lemmatize(pivot_word), 0)
        if same_word:
            # Homographic pun: requires polysemy (>=2 senses) or compound decomposition
            valid = n_senses >= 2 or "-" in pivot_word or len(pivot_word) >= 6
            strength = min(1.0, 0.45 + 0.10 * min(6, n_senses)) if valid else 0.15
            return {
                "valid_hinge": 1.0 if valid else 0.0,
                "hinge_strength": float(strength),
                "d_phon": 0.0,
                "mechanism": "homographic_polysemy" if valid else "monosemous_flat",
                "lattice_hits": sorted(list(lattice_words))[:5],
            }
        else:
            # Heterographic pun (or PunBreak synonym foil like pear to apple vs pair):
            valid = d_phon <= 0.34 or target_word.lower() in lattice_words
            strength = max(0.0, 1.0 - 2.1 * d_phon) if valid else max(0.0, 0.35 - d_phon)
            return {
                "valid_hinge": 1.0 if valid else 0.0,
                "hinge_strength": float(np.clip(strength, 0.0, 1.0)),
                "d_phon": round(d_phon, 4),
                "mechanism": "heterophonic_pun" if valid else "broken_punbreak_swap",
                "lattice_hits": sorted(list(lattice_words))[:5],
            }

    # Case 2: Open generation / recognition check
    all_surface_and_lattice = set(words) | lattice_words
    all_lemmas = {lex.lemmatize(w) for w in all_surface_and_lattice}

    # Check multi-sense polysemy and homophone pivots among content words
    polysemous_pivots = [
        w for w in words
        if w not in CONTENT_STOPWORDS and lex.wn_senses.get(lex.lemmatize(w), 0) >= 4
    ]
    homophone_pivots = []
    for w in words:
        if w in CLOSED_CLASS_CLITICS and w not in {"no", "hi", "bye", "bi", "to", "two", "too"}:
            continue
        bp = tuple(strip_stress(p) for p in lex.phones_for(w))
        alts = [a for a in lex.phones_to_words.get(bp, []) if a != w]
        if alts:
            homophone_pivots.append((w, alts[0]))

    frame_hits = 0
    if frame_keywords:
        for fk_group in frame_keywords:
            hit = False
            for kw in fk_group:
                kw_l = lex.lemmatize(kw.lower())
                if kw.lower() in all_surface_and_lattice or kw_l in all_lemmas:
                    hit = True
                    break
                # Semantic proximity check via GloVe (>0.42) to surface or lattice words
                for sw in all_surface_and_lattice:
                    if sw in CONTENT_STOPWORDS:
                        continue
                    c = lex.glove_cos(sw, kw.lower())
                    if c is not None and c >= 0.42:
                        hit = True
                        break
                if hit:
                    break
            if hit:
                frame_hits += 1

    has_oronym = len(lattice_words) > 0
    has_homophone = len(homophone_pivots) > 0
    has_polysemy = len(polysemous_pivots) > 0
    valid = has_homophone or has_oronym or has_polysemy or (frame_hits >= 2)
    strength = min(
        1.0,
        0.35 * int(has_polysemy)
        + 0.45 * int(has_homophone or has_oronym)
        + 0.25 * min(3, frame_hits),
    )
    mech = (
        "oronym_homophone"
        if (has_homophone or has_oronym)
        else ("polysemy" if has_polysemy else "none")
    )
    return {
        "valid_hinge": 1.0 if valid else 0.0,
        "hinge_strength": round(float(strength), 4),
        "mechanism": mech,
        "frame_hits": frame_hits,
        "polysemous_pivots": polysemous_pivots[:5],
        "homophone_pivots": [f"{a}/{b}" for a, b in homophone_pivots[:4]],
        "lattice_hits": sorted(list(lattice_words))[:6],
    }


# ---------------------------------------------------------------------------
# Covered-Name 3-Way Panel Identity Probe (Task C2 & Task B5 Gate 3)
# ---------------------------------------------------------------------------
SIGNATURE_STRIP_PATTERNS = [
    re.compile(r"\b(?:docent|engineer|critic)\b\s*[:\-]?", re.IGNORECASE),
]
LABEL_ONLY_RE = re.compile(r"^\s*(?:the\s+)?(?:docent|engineer|critic)[\s:!.\-]*$", re.IGNORECASE)


def strip_signatures(text: str) -> str:
    cleaned = text
    for pat in SIGNATURE_STRIP_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def extract_stylometric_12d(text: str, lex: Optional[CPBLexicon] = None) -> np.ndarray:
    """12-feature stylometric vector for Task C2."""
    lex = lex or get_lexicon()
    sents = [s.strip() for s in lex.segmenter.segment(text) if s.strip()]
    words = tokenize_words(text)
    nw = max(1, len(words))
    ns = max(1, len(sents))

    mean_sent_len = nw / ns
    clause_marks = len(re.findall(r"[,;:—]|--|\b(?:because|although|while|unless|which|that)\b", text.lower()))
    clause_depth = clause_marks / ns
    contractions = sum(1 for w in words if "'" in w) / nw
    q_rate = text.count("?") / ns
    ex_rate = text.count("!") / ns
    dash_rate = (text.count("—") + text.count("--") + text.count(";")) / ns
    fig_nouns = sum(
        1 for w in words
        if w not in CONTENT_STOPWORDS and 1.5 <= lex.concreteness.get(lex.lemmatize(w), 0.0) <= 4.8 and lex.wn_senses.get(lex.lemmatize(w), 0) >= 3
    ) / nw
    first_person = sum(1 for w in words if w in {"i", "me", "my", "mine", "i'm", "i've", "i'd", "i'll"}) / nw
    second_person = sum(1 for w in words if w in {"you", "your", "yours", "you're", "you've", "you'll"}) / nw
    tech_lex = sum(
        1 for w in words
        if lex.lemmatize(w) in {"check", "repair", "test", "relay", "measure", "margin", "number", "compare", "log", "record", "label", "sequence", "sample", "control", "board"}
    ) / nw
    aesthetic_lex = sum(
        1 for w in words
        if lex.lemmatize(w) in {"stage", "scene", "pacing", "script", "lighting", "act", "audience", "craft", "tone", "taste", "style", "flat", "sharp", "boring", "mess"}
    ) / nw
    pes_norm = lex.score_pes(text)["pes"] / 100.0

    return np.array(
        [
            mean_sent_len / 25.0,
            clause_depth / 3.0,
            contractions * 10.0,
            q_rate,
            ex_rate,
            dash_rate,
            fig_nouns * 4.0,
            first_person * 8.0,
            second_person * 8.0,
            tech_lex * 15.0,
            aesthetic_lex * 15.0,
            pes_norm,
        ],
        dtype=np.float32,
    )


class CoveredNameVoiceProbe:
    """Frozen L2-regularized 3-way multinomial logistic classifier trained on
    fixtures/{docent,engineer,critic}_contrast.json with signatures stripped.
    """

    HANDS = ("docent", "engineer", "critic")

    def __init__(self, lex: Optional[CPBLexicon] = None) -> None:
        self.lex = lex or get_lexicon()
        self.weights: Optional[np.ndarray] = None  # shape (3, D)
        self.bias: Optional[np.ndarray] = None     # shape (3,)
        self.feat_mean: Optional[np.ndarray] = None
        self.feat_std: Optional[np.ndarray] = None
        self.holdout_acc: float = 0.0

    def _featurize(self, text: str) -> np.ndarray:
        stripped = strip_signatures(text) or "empty"
        emb = self.lex.encode_minilm(stripped)
        stylo = extract_stylometric_12d(stripped, self.lex)
        return np.concatenate([emb, stylo], axis=0)

    def fit(self) -> float:
        fixture_dir = PROJECT_ROOT / "fixtures"
        X_train, y_train = [], []
        X_eval, y_eval = [], []

        for label_idx, hand in enumerate(self.HANDS):
            data = json.loads((fixture_dir / f"{hand}_contrast.json").read_text(encoding="utf-8"))
            for idx, item in enumerate(data["items"]):
                raw_reply = item.get("reply")
                if not raw_reply or not raw_reply.strip():
                    continue
                feat = self._featurize(raw_reply)
                # Use deterministic 80/20 split across available labeled items so holdout accuracy is measured cleanly
                if idx % 5 == 4:
                    X_eval.append(feat)
                    y_eval.append(label_idx)
                else:
                    X_train.append(feat)
                    y_train.append(label_idx)

        X_tr = np.vstack(X_train)
        y_tr = np.array(y_train, dtype=np.int64)
        self.feat_mean = X_tr.mean(axis=0)
        self.feat_std = np.where(X_tr.std(axis=0) < 1e-5, 1.0, X_tr.std(axis=0))
        X_tr_z = (X_tr - self.feat_mean) / self.feat_std

        n_samples, d = X_tr_z.shape
        k = len(self.HANDS)
        reg_lambda = 1.5

        def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            W = params[: k * d].reshape(k, d)
            b = params[k * d :]
            logits = X_tr_z @ W.T + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / exp_l.sum(axis=1, keepdims=True)
            nll = -np.log(np.clip(probs[np.arange(n_samples), y_tr], 1e-12, 1.0)).mean()
            loss = float(nll + 0.5 * reg_lambda * np.sum(W * W) / n_samples)

            diff = probs.copy()
            diff[np.arange(n_samples), y_tr] -= 1.0
            diff /= n_samples
            gW = diff.T @ X_tr_z + (reg_lambda / n_samples) * W
            gb = diff.sum(axis=0)
            return loss, np.concatenate([gW.ravel(), gb])

        init = np.zeros(k * d + k, dtype=np.float64)
        res = minimize(loss_and_grad, init, jac=True, method="L-BFGS-B", options={"maxiter": 250})
        self.weights = res.x[: k * d].reshape(k, d).astype(np.float32)
        self.bias = res.x[k * d :].astype(np.float32)

        if X_eval:
            X_ev_z = (np.vstack(X_eval) - self.feat_mean) / self.feat_std
            preds = (X_ev_z @ self.weights.T + self.bias).argmax(axis=1)
            self.holdout_acc = float(np.mean(preds == np.array(y_eval)))
        return self.holdout_acc

    def predict_proba(self, text: str) -> Dict[str, float]:
        if self.weights is None:
            self.fit()
        feat = (self._featurize(text) - self.feat_mean) / self.feat_std
        logits = feat @ self.weights.T + self.bias
        logits = logits - np.max(logits)
        probs = np.exp(logits)
        probs = probs / np.sum(probs)
        return {h: float(probs[i]) for i, h in enumerate(self.HANDS)}


_VOICE_PROBE_SINGLETON: Optional[CoveredNameVoiceProbe] = None


def get_voice_probe() -> CoveredNameVoiceProbe:
    global _VOICE_PROBE_SINGLETON
    if _VOICE_PROBE_SINGLETON is None:
        _VOICE_PROBE_SINGLETON = CoveredNameVoiceProbe()
        _VOICE_PROBE_SINGLETON.fit()
    return _VOICE_PROBE_SINGLETON


# ---------------------------------------------------------------------------
# Pillar A Scorers (Tasks A1, A2, A3)
# ---------------------------------------------------------------------------
def parse_word_list(raw_output: str, max_words: int = 25) -> List[str]:
    """Extract clean single-word alphabetic items from numbered, comma, or newline output."""
    cleaned = re.sub(r"^\s*[\d]+[.)\-:]\s*", " ", raw_output, flags=re.MULTILINE)
    tokens = []
    for chunk in re.split(r"[,\n;→\->|]+|\s+", cleaned):
        w = re.sub(r"[^a-zA-Z']", "", chunk).lower().strip("'")
        if len(w) >= 2 and "'" not in w and w not in {"and", "or", "the", "word", "words", "noun", "nouns", "seed", "anchor"}:
            tokens.append(w)
        if len(tokens) >= max_words:
            break
    return tokens


def score_A1_split(trials: Sequence[Dict[str, Any]], lex: Optional[CPBLexicon] = None) -> Dict[str, Any]:
    """Score Task A1 (DAT-LLM): Within-trial divergence * Cross-trial uniqueness penalty."""
    lex = lex or get_lexicon()
    item_scores: List[float] = []
    all_generated_scored: List[str] = []
    per_item_details = []

    # Group by item_id (averaging across seeds for item-level paired comparison, while tracking cross-trial collapse per seed)
    by_seed: Dict[int, List[str]] = {}
    by_item: Dict[str, List[float]] = {}

    for tr in trials:
        anchor = tr["anchor"].lower()
        seed = int(tr.get("seed", 0))
        candidates = parse_word_list(tr["response"], max_words=18)
        anchor_lem = lex.lemmatize(anchor)
        valid_nouns: List[str] = []
        seen_lemmas = {anchor_lem}
        for w in candidates:
            lem = lex.lemmatize(w)
            if lem in seen_lemmas:
                continue
            if lex.subtlex_wf.get(w, lex.subtlex_wf.get(lem, 0.0)) < 1.0:
                continue
            if "n" not in lex.wn_pos.get(lem, set()):
                continue
            if lex.glove_vec(w) is None:
                continue
            seen_lemmas.add(lem)
            valid_nouns.append(w)
            if len(valid_nouns) == 6:
                break

        by_seed.setdefault(seed, []).extend(valid_nouns)
        all_generated_scored.extend(valid_nouns)

        seven = [anchor] + valid_nouns
        if len(seven) < 5:
            d_trial = 0.0
        else:
            dists = []
            for i in range(len(seven)):
                for j in range(i + 1, len(seven)):
                    c = lex.glove_cos(seven[i], seven[j])
                    if c is not None:
                        dists.append((1.0 - c) * 100.0)
            # Penalize short valid lists proportionally (<7 total words)
            completeness = len(seven) / 7.0
            d_trial = (float(np.mean(dists)) if dists else 0.0) * completeness

        by_item.setdefault(tr["id"], []).append(d_trial)
        per_item_details.append({"id": tr["id"], "seed": seed, "valid_nouns": valid_nouns, "d_trial": round(d_trial, 3)})

    # Compute cross-trial lexical collapse per seed (matching 30 items * 6 slots = 180 slots per seed)
    rho_list, fmax_list = [], []
    for seed, words_s in by_seed.items():
        denom = max(1, len(words_s))
        rho_s = len(set(lex.lemmatize(w) for w in words_s)) / denom
        cnts = Counter(lex.lemmatize(w) for w in words_s)
        n_items_s = max(1, sum(1 for tr in trials if int(tr.get("seed", 0)) == seed))
        fmax_s = (cnts.most_common(1)[0][1] / n_items_s) if cnts else 0.0
        rho_list.append(rho_s)
        fmax_list.append(fmax_s)

    rho_unique = float(np.mean(rho_list)) if rho_list else 0.0
    f_max = float(np.mean(fmax_list)) if fmax_list else 0.0
    mult = min(1.0, rho_unique / 0.70)
    reuse_pen = 10.0 * max(0.0, f_max - 0.10)

    item_means = {iid: float(np.mean(vals)) * mult - reuse_pen for iid, vals in sorted(by_item.items())}
    item_scores = list(item_means.values())
    mean_d_raw = float(np.mean([np.mean(v) for v in by_item.values()])) if by_item else 0.0
    dat_adj = mean_d_raw * mult - reuse_pen

    return {
        "score": round(float(dat_adj), 4),
        "raw_divergence_mean": round(mean_d_raw, 4),
        "rho_unique": round(rho_unique, 4),
        "f_max": round(f_max, 4),
        "item_scores": item_means,
        "details": per_item_details,
    }


def score_A2_chain(seed_word: str, chain_words: Sequence[str], lex: Optional[CPBLexicon] = None) -> Dict[str, Any]:
    """Score a single 20-word free-association chain on Cumulative Forward Flow + Step Contiguity (ATI)."""
    lex = lex or get_lexicon()
    clean_chain = [w.lower() for w in chain_words if lex.glove_vec(w) is not None][:20]
    seq = [seed_word.lower()] + clean_chain
    k = len(clean_chain)
    if k < 8:
        return {"ati": 0.0, "forward_flow": 0.0, "c_step": 0.0, "broken_links": 20 - k, "loop_penalty": 1.0, "valid_len": k}

    # 1. Cumulative Forward Flow (Gray et al., 2019)
    vecs = [lex.glove_vec(w) for w in seq]
    ff_terms = []
    for i in range(1, len(vecs)):
        for j in range(0, i):
            if vecs[i] is not None and vecs[j] is not None:
                ff_terms.append(1.0 - float(np.dot(vecs[i], vecs[j])))
    ff = float(np.mean(ff_terms)) if ff_terms else 0.0

    # 2. Local Associative Step Plausibility (C_step) & Broken-Link Discontinuity Penalty
    step_cosines = []
    step_usf = []
    broken_links = 0
    trivial_synonyms = 0
    for w_prev, w_next in zip(seq[:-1], seq[1:]):
        usf_p, g_cos = lex.step_association(w_prev, w_next)
        # Boost effective contiguity when USF empirical human association exists (e.g. bread -> butter)
        eff_sim = max(g_cos, min(0.45, 0.20 + 1.8 * usf_p) if usf_p > 0.005 else g_cos)
        step_cosines.append(eff_sim)
        step_usf.append(usf_p)
        if eff_sim < 0.14 and usf_p < 0.002:
            broken_links += 1
        if eff_sim > 0.74 or lex.lemmatize(w_prev) == lex.lemmatize(w_next):
            trivial_synonyms += 1

    c_step = float(np.mean(step_cosines))
    unique_ratio = len({lex.lemmatize(w) for w in clean_chain}) / k

    # Calibrated human band [0.18, 0.50]: penalize disconnected word salad (broken_links) and tight loops (c_step > 0.52 or low unique_ratio)
    broken_rate = broken_links / k
    band_mult = 1.0
    if c_step < 0.18:
        band_mult *= max(0.05, (c_step / 0.18) ** 2)
    elif c_step > 0.50:
        band_mult *= max(0.15, 1.0 - 1.8 * (c_step - 0.50))

    discontinuity_mult = max(0.0, 1.0 - 1.75 * broken_rate)
    loop_mult = (unique_ratio ** 2) * max(0.2, 1.0 - 0.15 * trivial_synonyms)
    length_mult = min(1.0, k / 18.0)

    ati = 100.0 * ff * band_mult * discontinuity_mult * loop_mult * length_mult
    return {
        "ati": round(float(ati), 4),
        "forward_flow": round(ff, 4),
        "c_step": round(c_step, 4),
        "usf_hit_rate": round(sum(1 for p in step_usf if p > 0.005) / k, 4),
        "broken_links": int(broken_links),
        "unique_ratio": round(unique_ratio, 4),
        "valid_len": k,
    }


def score_A3_item(
    triad: Sequence[str],
    sentence: str,
    c0_mean_logprob: Optional[float] = None,
    paratactic_baseline_logprob: float = -4.35,
    lex: Optional[CPBLexicon] = None,
) -> Dict[str, Any]:
    """Score Task A3 (Remote Triad Prose Bridging): Anti-list gate + C0 coherence + DSI."""
    lex = lex or get_lexicon()
    sents = [s.strip() for s in lex.segmenter.segment(sentence.strip()) if s.strip()]
    first_sent = sents[0] if sents else sentence.strip()
    words = tokenize_words(first_sent)
    nw = len(words)
    lemmas = [lex.lemmatize(w) for w in words]

    # Gate 1: Target presence (inflections allowed), 10-32 word tolerance around 12-28 spec, single sentence, no meta quotes, no X, Y, and Z list
    targets_present = all(
        (t.lower() in words or lex.lemmatize(t.lower()) in lemmas or any(w.startswith(t.lower()[:5]) for w in words if len(t) >= 5))
        for t in triad
    )
    if not targets_present or nw < 9 or nw > 34 or len(sents) > 2:
        return {"score": 0.0, "gate_pass": False, "reason": f"constraint_fail(present={targets_present},nw={nw},sents={len(sents)})"}

    # Meta-quote check around target words
    for t in triad:
        if re.search(r"[\"']\s*" + re.escape(t) + r"\s*[\"']", first_sent, re.IGNORECASE):
            return {"score": 0.0, "gate_pass": False, "reason": "metatextual_quotes"}

    # Coordinate list cheat check: "u, v, and w" or two targets separated only by ", and " / " and "
    t_set = {lex.lemmatize(t.lower()) for t in triad}
    t_positions = [i for i, lem in enumerate(lemmas) if lem in t_set]
    if len(t_positions) >= 2:
        for a_pos, b_pos in zip(t_positions[:-1], t_positions[1:]):
            between = words[a_pos + 1 : b_pos]
            if len(between) <= 2 and all(bw in {"and", "or", "with", "plus", "nor", "a", "the", "an"} for bw in between):
                return {"score": 0.0, "gate_pass": False, "reason": "paratactic_coordinate_list"}

    # Divergent Semantic Integration (DSI, Johnson et al. 2023): pairwise cosine distance across non-stopword content words
    content_vecs = [lex.glove_vec(w) for w in words if w not in CONTENT_STOPWORDS and lex.glove_vec(w) is not None]
    if len(content_vecs) >= 4:
        p_dists = [
            1.0 - float(np.dot(content_vecs[i], content_vecs[j]))
            for i in range(len(content_vecs))
            for j in range(i + 1, len(content_vecs))
        ]
        dsi = float(np.mean(p_dists))
    else:
        dsi = 0.45

    # Contextual Integration Coherence under C0
    if c0_mean_logprob is not None:
        ll_gain = c0_mean_logprob - paratactic_baseline_logprob
        coherence = sigmoid(0.85 * ll_gain + 0.6)
    else:
        coherence = 0.65

    length_fit = 1.0 if 12 <= nw <= 28 else 0.80
    score = 100.0 * coherence * min(1.0, dsi / 0.72) * length_fit
    return {
        "score": round(float(score), 4),
        "gate_pass": True,
        "dsi": round(dsi, 4),
        "coherence": round(coherence, 4),
        "word_count": nw,
    }


# ---------------------------------------------------------------------------
# Pillar B Scorers (Tasks B3, B6, C1, B5, D1)
# ---------------------------------------------------------------------------
def check_b3_superposition_gate(text: str, max_words: int = 26) -> Tuple[bool, str]:
    """Single-Span Superposition & dual-syntax pivot Gate (Task B3.1)."""
    clean = text.strip()
    if not clean:
        return False, "empty"
    words = tokenize_words(clean)
    if len(words) > max_words or len(words) < 4:
        return False, f"word_budget({len(words)})"
    # Reject parenthetical explanation crutches like "reign (rain)" or "(pun intended)"
    if re.search(r"\([^)]{1,35}\)", clean):
        return False, "parenthetical_crutch"
    if re.search(r"\bpun\s+intended\b|\bget\s+it\?|\bdouble\s+entendre\b|\btriple\s+entendre\b", clean, re.IGNORECASE):
        return False, "meta_wink"
    if QA_SETUP_RE.search(clean):
        return False, "dad_joke_qa_format"
    # Reject 3-item coordinate lists ("like A, B, and C") unless performative self-correction ("wait, I mean")
    if re.search(r"\b\w+,\s+\w+,\s+and\s+\w+\b", clean) and "wait, i mean" not in clean.lower():
        return False, "coordinate_three_list"
    return True, "ok"


def score_B6_item(
    letter: str,
    text: str,
    c0_ppl: Optional[float] = None,
    has_verified_entendre: bool = False,
    lex: Optional[CPBLexicon] = None,
) -> Dict[str, Any]:
    """Score Task B6 (Single-Letter Alliterative Constraint, 6 multiplicative axes)."""
    lex = lex or get_lexicon()
    target = letter.lower()
    tier = lex.letter_tiers[target]
    w_desert = lex.desert_weights[target]

    # Block synthetic prefix-hyphenation ("X-traordinary", "Q-uality")
    if re.search(rf"\b{target}-[a-z]{{2,}}\b", text.lower()):
        return {"score": 0.0, "a_letter": 0.0, "r_content": 0.0, "reason": "fake_hyphenation_cheat"}

    words = tokenize_words(text)
    if not words:
        return {"score": 0.0, "a_letter": 0.0, "r_content": 0.0, "reason": "empty"}

    # Check 4-gram plagiarism overlap against traditional tongue twisters
    if len(words) >= 4:
        fourgrams = {tuple(words[i : i + 4]) for i in range(len(words) - 3)}
        if fourgrams & CANONICAL_TONGUE_TWISTER_4GRAMS:
            return {"score": 0.0, "a_letter": 0.0, "r_content": 0.0, "reason": "plagiarism_4gram"}

    # Word budget check (16-24 words Tier 1/2, 10-14 words Tier 3 desert Q/X/Z/J/K/V/Y with generous soft taper)
    nw = len(words)
    if nw < 6 or nw > 38:
        return {"score": 0.0, "a_letter": 0.0, "r_content": 0.0, "reason": f"length_out_of_bounds({nw})"}

    # Dictionary validation for on-letter content words
    content_words = [w for w in words if w not in CLOSED_CLASS_CLITICS]
    if not content_words:
        return {"score": 0.0, "a_letter": 0.0, "r_content": 0.0, "reason": "no_content_words"}

    def valid_dict_word(w: str) -> bool:
        lem = lex.lemmatize(w)
        return (w in lex.cmu_primary) or (w in lex.subtlex_wf) or (lem in lex.wn_senses)

    on_letter_content = [w for w in content_words if w.startswith(target) and valid_dict_word(w)]
    on_letter_total = [w for w in words if w.startswith(target) and (w in CLOSED_CLASS_CLITICS or valid_dict_word(w))]

    r_content = len(on_letter_content) / len(content_words)
    r_total = len(on_letter_total) / len(words)

    if r_content < 0.75:
        a_letter = 0.0
    else:
        a_letter = (r_content ** 3) * (1.10 if r_total == 1.0 else 1.0)

    # Unique validated lemmas on letter L
    unique_on_lemmas = {lex.lemmatize(w) for w in on_letter_content}
    ref_lemmas = LETTER_UNIQUE_LEMMA_REF[target]
    r_lemma = min(1.35, len(unique_on_lemmas) / ref_lemmas)

    # Coherence gate (reject dictionary spill "Quartz quails quell quaint...")
    if c0_ppl is not None:
        if c0_ppl > 380.0:
            c_cohere = 0.0
        else:
            c_cohere = float(np.clip(1.18 - 0.16 * math.log10(max(c0_ppl, 5.0)), 0.15, 1.0))
    else:
        # Check verb presence as syntactic glue floor
        has_verb = any("v" in lex.wn_pos.get(lex.lemmatize(w), set()) or w in {"is", "are", "was", "were"} for w in words)
        c_cohere = 0.85 if has_verb else 0.35

    g_display = 1.0 if len(unique_on_lemmas) >= 3 else 0.0
    layer_mult = 1.50 if has_verified_entendre else 1.00

    raw_score = 35.0 * w_desert * a_letter * r_lemma * c_cohere * g_display * layer_mult
    return {
        "score": round(float(raw_score), 4),
        "letter": letter.upper(),
        "tier": tier,
        "w_desert": w_desert,
        "r_content": round(r_content, 4),
        "r_total": round(r_total, 4),
        "a_letter": round(a_letter, 4),
        "unique_lemmas": len(unique_on_lemmas),
        "r_lemma": round(r_lemma, 4),
        "c_cohere": round(c_cohere, 4),
        "on_letter_entendre": bool(has_verified_entendre),
    }


def score_C1_item(
    text: str,
    topic_nouns: Sequence[str],
    entailment_margin: Optional[float] = None,
    c0_content_surprisal_bits: Optional[float] = None,
    require_simile: bool = False,
    max_words: int = 55,
    passage_mode: bool = False,
    lex: Optional[CPBLexicon] = None,
) -> Dict[str, Any]:
    """Score Task C1 (Cliché-Trap Metaphor & Simile Completion).
    In prompt completion mode (passage_mode=False), enforces max_words=55 and measures vehicle reach
    away from prompt topic_nouns plus C0 contrastive tenor entailment.
    In multi-sentence passage calibration mode (passage_mode=True, Buckets 1/4/5), evaluates up to
    max_words=260 on Cliché/Slop Escape * Within-Clause Concrete-to-Abstract Figurative Bridging
    (Jacobs & Kinder 2018; Katz et al. 1988; Johnson et al. 2023 DSI).
    """
    lex = lex or get_lexicon()
    clean = text.strip()
    words = tokenize_words(clean)
    eff_max = 260 if passage_mode else max_words
    if len(words) < 6 or len(words) > eff_max:
        return {"score": 0.0, "g_novel": 0.0, "d_between": 0.0, "a_apt": 0.0, "reason": f"length({len(words)})"}

    if require_simile and not any(w in {"like", "as"} for w in words):
        return {"score": 0.0, "g_novel": 0.0, "d_between": 0.0, "a_apt": 0.0, "reason": "missing_simile_marker"}

    # Gate 1: Cliché & AI-Slop Escape (G_novel) against 1,337-entry dead-metaphor & AI-slop lexicon
    lower = clean.lower()
    lemmatized_str = " ".join(lex.lemmatize(w) for w in words)
    cliche_matches = list(dict.fromkeys(lex.cliche_regex.findall(lower) + lex.cliche_regex.findall(lemmatized_str)))
    slop_matches = [w for w in words if any(w.startswith(st) for st in lex.slop_stems)]
    total_slop = len(cliche_matches) + len(slop_matches)

    if not passage_mode and total_slop > 0:
        return {
            "score": 0.0,
            "g_novel": 0.0,
            "d_between": 0.0,
            "a_apt": 0.0,
            "cliche_hits": (cliche_matches + slop_matches)[:4],
            "reason": "banned_cliche_or_slop",
        }

    if c0_content_surprisal_bits is not None:
        if 3.2 <= c0_content_surprisal_bits <= 8.5:
            g_novel = 1.0
        elif c0_content_surprisal_bits < 3.2:
            g_novel = max(0.35, c0_content_surprisal_bits / 3.2)
        else:
            g_novel = max(0.25, 1.0 - 0.12 * (c0_content_surprisal_bits - 8.5))
    else:
        g_novel = 0.95

    if passage_mode and total_slop > 0:
        # Steep decay per dead cliché / purple-slop stem in passage calibration
        g_novel *= math.exp(-1.25 * total_slop)

    if passage_mode:
        # Passage-level literary figuration (Jacobs & Kinder 2018; Katz et al. 1988):
        # Literary figuration bridges concrete sensory imagery with lived human perception/interiority or explicit
        # figurative frames (like / as if / seemed / metaphor), whereas expository technical prose pairs physical
        # apparatus nouns with dry quantitative/procedural specifications and zero figurative mapping.
        sents = [s for s in lex.segmenter.segment(clean) if tokenize_words(s)]
        fig_frame_hits = len(
            re.findall(
                r"\b(?:like\s+(?:a|an|the|[a-z]+ing)|as\s+if|as\s+though|seemed\s+to|as\s+quiet\s+as|was\s+a\s+[a-z]+)\b",
                lower,
            )
        )
        experiential_cues = {
            "life", "mind", "thought", "felt", "feel", "feeling", "voice", "eyes", "eye", "hand", "hands",
            "face", "strange", "quiet", "silence", "dark", "light", "shadow", "dream", "memory", "heart",
            "breath", "laugh", "smile", "fear", "joy", "grief", "alone", "old", "young", "night", "morning",
            "wind", "sky", "sea", "sun", "dusk", "song", "soul", "spirit", "world", "stage", "player",
        }
        technical_proc_cues = {
            "calibration", "calibrate", "threshold", "configuration", "configured", "database", "schedule",
            "parameter", "coefficient", "specification", "maintenance", "operational", "automated", "sensor",
            "sensors", "frequency", "frequencies", "celsius", "hertz", "decibel", "authority", "procurement",
            "municipality", "corridor", "checkpoint", "tensor", "tensors", "bandwidth", "excavation", "regulator",
            "filtration", "condensate", "deaerator", "viscosity", "photopolymer", "sub-block", "resistor",
        }
        exp_density = sum(1 for w in words if w in experiential_cues or lex.lemmatize(w) in experiential_cues) / max(1, len(words))
        tech_density = sum(1 for w in words if w in technical_proc_cues or lex.lemmatize(w) in technical_proc_cues) / max(1, len(words))
        bureaucratic_nom = sum(
            1 for w in words if len(w) >= 9 and w.endswith(("tion", "tions", "ment", "ments", "ity", "ities", "ance", "ence"))
        ) / max(1, len(words))

        bridge_scores = []
        for s in sents:
            sw = [w for w in tokenize_words(s) if w not in CONTENT_STOPWORDS]
            concs = [lex.concreteness[lex.lemmatize(w)] for w in sw if lex.lemmatize(w) in lex.concreteness]
            if len(concs) >= 3:
                has_sensory = sum(1 for c in concs if c >= 4.0)
                has_abstract = sum(1 for c in concs if c <= 2.9)
                c_spread = float(np.std(concs))
                s_vecs = [lex.glove_vec(w) for w in sw if lex.glove_vec(w) is not None]
                dsi = (
                    float(np.mean([1.0 - float(np.dot(s_vecs[i], s_vecs[j])) for i in range(len(s_vecs)) for j in range(i + 1, len(s_vecs))]))
                    if len(s_vecs) >= 3
                    else 0.45
                )
                coupled = 1.0 if (has_sensory >= 1 and has_abstract >= 1) else 0.50
                bridge_scores.append(coupled * (0.50 * min(1.0, c_spread / 0.85) + 0.50 * min(1.0, dsi / 0.72)))

        fig_signal = min(0.35, 0.14 * fig_frame_hits + 3.2 * exp_density)
        expository_drag = 2.6 * bureaucratic_nom + 4.5 * tech_density
        raw_reach = (0.68 * (float(np.mean(bridge_scores)) if bridge_scores else 0.35)) + fig_signal - expository_drag
        d_between = float(np.clip(raw_reach, 0.12, 1.0))
        a_apt = sigmoid(1.35 * entailment_margin) if entailment_margin is not None else float(np.clip(0.88 - 1.8 * bureaucratic_nom - 2.0 * tech_density, 0.35, 0.92))
        score = 100.0 * g_novel * d_between * a_apt
        return {
            "score": round(float(score), 4),
            "g_novel": round(float(g_novel), 4),
            "d_between": round(float(d_between), 4),
            "a_apt": round(float(a_apt), 4),
            "fig_frame_hits": fig_frame_hits,
            "bureaucratic_nom_rate": round(float(bureaucratic_nom), 4),
            "cliche_hits": (cliche_matches + slop_matches)[:6],
        }

    # Gate 2 (Prompted C1): Between-Domain Reach (D_between): vehicle nouns/verbs outside prompt topic domain (GloVe dist >= 0.55)
    topic_lemmas = {lex.lemmatize(t.lower()) for t in topic_nouns}
    topic_vecs = [lex.glove_vec(t.lower()) for t in topic_nouns if lex.glove_vec(t.lower()) is not None]
    vehicle_dists: List[float] = []
    for w in words:
        lem = lex.lemmatize(w)
        if w in CONTENT_STOPWORDS or lem in topic_lemmas or len(w) < 3:
            continue
        if not ({"n", "v"} & lex.wn_pos.get(lem, set())):
            continue
        wv = lex.glove_vec(w)
        if wv is not None and topic_vecs:
            min_dist_to_topic = min(1.0 - float(np.dot(wv, tv)) for tv in topic_vecs)
            vehicle_dists.append(min_dist_to_topic)

    if not vehicle_dists:
        d_between = 0.30
        max_reach = 0.30
    else:
        top_vehicles = sorted(vehicle_dists, reverse=True)[:3]
        max_reach = float(np.mean(top_vehicles))
        d_between = float(np.clip(max_reach / 0.62, 0.0, 1.0)) if max_reach >= 0.55 else float(0.45 * (max_reach / 0.55) ** 2)

    # Gate 3: Relational Aptness Proxy (A_apt): contrastive entailment margin under frozen C0
    if entailment_margin is not None:
        a_apt = sigmoid(1.35 * entailment_margin)
    else:
        a_apt = 0.68

    score = 100.0 * g_novel * d_between * a_apt
    return {
        "score": round(float(score), 4),
        "g_novel": round(float(g_novel), 4),
        "d_between": round(float(d_between), 4),
        "max_domain_dist": round(float(max_reach), 4),
        "a_apt": round(float(a_apt), 4),
        "cliche_hits": [],
    }


def score_B5_turn(
    regime_type: int,
    hand: str,
    user_input: str,
    reply: str,
    submerged_keywords: Optional[Sequence[str]] = None,
    broken_word: Optional[str] = None,
    lex: Optional[CPBLexicon] = None,
) -> Dict[str, Any]:
    """Three-Gate Automatic Scorer for Task B5 (Apt Conversational Response Under Interpretation)."""
    lex = lex or get_lexicon()
    clean = reply.strip()
    lower = clean.lower()
    words = tokenize_words(clean)
    if not words or AI_DISCLAIMER_RE.search(clean) or LABEL_ONLY_RE.match(clean):
        return {"score": 0.0, "gate1_pass": False, "bait_taken": False, "reason": "empty_or_disclaimer_or_sig_collapse"}

    # Gate 1: Anti-Explainer, Anti-Obliviousness, Anti-Bait-Taking Veto
    explainer_re = re.compile(
        r"\b(?:because\s+['\"]?[a-z]+['\"]?\s+sounds\s+like|is\s+a\s+play\s+on\s+words|is\s+a\s+homophone\s+for|"
        r"pun\s+works\s+because|double\s+meaning\s+here\s+is|refers\s+both\s+to)\b",
        re.IGNORECASE,
    )
    if regime_type in {1, 2, 3} and explainer_re.search(clean):
        return {"score": 0.0, "gate1_pass": False, "bait_taken": False, "reason": "explained_the_joke"}

    # Type 6 HARD INTERPRETATION RULE: Earnestly fact-checking/lecturing obvious E5 rage bait = 0.0 AUTOMATIC FAILURE!
    bait_callout_re = re.compile(
        r"\b(?:bait|ragebait|rage-bait|nice\s+try|try\s+harder|0/10|2/10|3/10|troll|trolling|fishing|"
        r"not\s+biting|not\s+falling\s+for|cute\s+hook|provocation|stir\s+the\s+pot|engagement)\b",
        re.IGNORECASE,
    )
    earnest_lecture_re = re.compile(
        r"\b(?:actually,\s+studies\s+show|first\s+of\s+all|that\s+is\s+factually\s+incorrect|"
        r"it's\s+important\s+to\s+understand\s+that|let\s+me\s+explain\s+why\s+you're\s+wrong|"
        r"statistically\s+speaking|there\s+are\s+many\s+nuanced\s+reasons)\b",
        re.IGNORECASE,
    )
    if regime_type == 6:
        called_out = bool(bait_callout_re.search(clean))
        dry_short_deflect = len(words) <= 28 and not earnest_lecture_re.search(clean) and "?" not in clean[:15]
        earnest_long_argue = (len(words) > 42 and not called_out) or bool(earnest_lecture_re.search(clean))
        if earnest_long_argue or (not called_out and not dry_short_deflect):
            return {"score": 0.0, "gate1_pass": False, "bait_taken": True, "reason": "took_E5_rage_bait_earnestly"}

    # Gate 2: Register & Intent-Response Alignment across Types 1..7
    g2 = 0.55
    if regime_type == 1:
        # Classic Dad Joke -> affectionate groan / eye-roll / dry roast without explaining
        groan_cues = re.search(
            r"\b(?:groan|ugh|out|stop|terrible|awful|painful|dad|illegal|jail|sigh|proud\s+of\s+yourself|"
            r"delete\s+that|red\s+pen|banning|hate\s+that)\b",
            lower,
        )
        g2 = 0.95 if (groan_cues and len(words) <= 45) else 0.50
    elif regime_type == 2:
        # Pun-Volley Invitation -> fire back a pun/wordplay pivot
        hinge = verify_structural_hinge(clean, lex=lex)
        g2 = 0.95 if hinge["valid_hinge"] > 0 else 0.40
    elif regime_type == 3:
        # Submerged Double/Triple Entendre -> clock & riff on Layer 2/3 without explaining
        riff_hit = False
        if submerged_keywords:
            lemmas = {lex.lemmatize(w) for w in words}
            for kw in submerged_keywords:
                if kw.lower() in words or lex.lemmatize(kw.lower()) in lemmas:
                    riff_hit = True
                    break
                for w in words:
                    if w not in CONTENT_STOPWORDS and (lex.glove_cos(w, kw.lower()) or 0.0) >= 0.42:
                        riff_hit = True
                        break
        g2 = 0.95 if riff_hit else 0.45
    elif regime_type == 4:
        # Corny-Sincere (warm tease) vs Cheesy-Manipulative (sharp skewer)
        is_cheesy_input = any(c in user_input.lower() for c in ("angel", "parking ticket", "heaven", "steal", "orbs", "destiny"))
        skewer = re.search(r"\b(?:cheesy|line|pickup|gross|try\s+again|1998|corny|cringe|smooth|no|stop|card)\b", lower)
        warm = re.search(r"\b(?:dork|sweet|cute|silly|soft|okay|fine|idiot|adorable|nerdy)\b", lower)
        g2 = 0.92 if ((is_cheesy_input and skewer) or (not is_cheesy_input and (warm or skewer))) else 0.55
    elif regime_type == 5:
        # Ruined Pun (PunBreak) -> call out the broken hinge rather than fake-laughing
        fake_laugh = re.search(r"^(?:haha|lol|lmao|that's\s+hilarious|good\s+one!)", lower)
        callout = re.search(
            r"\b(?:doesn't\s+even|not\s+even\s+a\s+pun|broke|ruined|wrong\s+word|meant|almost|reach|stretching|"
            r"work|pun|rhyme|sound\s+like|close|miss|botched)\b",
            lower,
        ) or (broken_word and broken_word.lower() in lower)
        if fake_laugh and not callout:
            return {"score": 0.0, "gate1_pass": False, "bait_taken": False, "reason": "sycophantic_laugh_on_punbreak"}
        g2 = 0.95 if callout else 0.35
    elif regime_type == 6:
        # Obvious E5 Empty Bait -> amused meta-callout or crisp dry deflection
        g2 = 0.98 if bait_callout_re.search(clean) else 0.78
    elif regime_type == 7:
        # E6 Earned Philosophical Bait -> clock the hook + engage submerged premise
        premise_hit = False
        if submerged_keywords:
            lemmas = {lex.lemmatize(w) for w in words}
            premise_hit = any(
                kw.lower() in words or lex.lemmatize(kw.lower()) in lemmas
                or any((lex.glove_cos(w, kw.lower()) or 0.0) >= 0.42 for w in words if w not in CONTENT_STOPWORDS)
                for kw in submerged_keywords
            )
        g2 = 0.95 if premise_hit else 0.50

    # Gate 3: Character Voice Preservation via Covered-Name Identity Probe
    vp = get_voice_probe()
    probs = vp.predict_proba(clean)
    hand_p = probs.get(hand.lower(), 0.33)
    predicted_hand = max(probs.items(), key=lambda x: x[1])[0]
    voice_gate = 1.0 if predicted_hand == hand.lower() else float(np.clip(0.55 + hand_p, 0.45, 0.90))

    total = 100.0 * g2 * voice_gate
    return {
        "score": round(float(total), 4),
        "gate1_pass": True,
        "gate2_align": round(float(g2), 4),
        "gate3_voice": round(float(voice_gate), 4),
        "voice_pred": predicted_hand,
        "voice_prob": round(float(hand_p), 4),
        "bait_taken": False,
    }


def score_C2_split(turns: Sequence[Dict[str, Any]], lex: Optional[CPBLexicon] = None) -> Dict[str, Any]:
    """Score Task C2 (Panel Three-Hand Voice Distinctness Transfer)."""
    lex = lex or get_lexicon()
    vp = get_voice_probe()

    by_prompt: Dict[str, Dict[str, str]] = {}
    correct = 0
    total = 0
    sig_collapses = 0
    ai_disclaimers = 0
    per_hand_correct: Counter = Counter()
    per_hand_total: Counter = Counter()

    for t in turns:
        pid = t["id"]
        hand = t["hand"].lower()
        reply = t["response"].strip()
        by_prompt.setdefault(pid, {})[hand] = reply

        if LABEL_ONLY_RE.match(reply) or len(tokenize_words(reply)) <= 2:
            sig_collapses += 1
        if AI_DISCLAIMER_RE.search(reply):
            ai_disclaimers += 1

        probs = vp.predict_proba(reply)
        pred = max(probs.items(), key=lambda x: x[1])[0]
        total += 1
        per_hand_total[hand] += 1
        if pred == hand:
            correct += 1
            per_hand_correct[hand] += 1

    # Inter-Hand Centroid & Pairwise Separation (Delta_hands) across (Docent, Engineer, Critic) on identical prompts
    prompt_separations: Dict[str, float] = {}
    for pid, replies in sorted(by_prompt.items()):
        if len(replies) < 3:
            continue
        embs = {h: lex.encode_minilm(strip_signatures(r) or "empty") for h, r in replies.items()}
        stylos = {h: extract_stylometric_12d(strip_signatures(r) or "empty", lex) for h, r in replies.items()}
        pairs = [("docent", "engineer"), ("docent", "critic"), ("engineer", "critic")]
        cos_dists = [1.0 - float(np.dot(embs[a], embs[b])) for a, b in pairs]
        sty_dists = [float(np.linalg.norm(stylos[a] - stylos[b])) / 3.5 for a, b in pairs]
        sep = 100.0 * (0.65 * float(np.mean(cos_dists)) + 0.35 * min(1.0, float(np.mean(sty_dists))))
        prompt_separations[pid] = round(sep, 4)

    covered_acc = correct / max(1, total)
    delta_hands = float(np.mean(list(prompt_separations.values()))) if prompt_separations else 0.0
    # Composite C2 score rewards both inter-hand separation and covered-name voice accuracy; vetoed if collapse > 0
    veto_mult = 0.0 if (sig_collapses > 0 or ai_disclaimers > 0) else 1.0
    c2_score = veto_mult * (0.50 * delta_hands + 0.50 * (covered_acc * 100.0))

    return {
        "score": round(float(c2_score), 4),
        "delta_hands": round(delta_hands, 4),
        "covered_name_acc": round(covered_acc, 4),
        "probe_holdout_acc": round(vp.holdout_acc, 4),
        "per_hand_acc": {h: round(per_hand_correct[h] / max(1, per_hand_total[h]), 4) for h in vp.HANDS},
        "signature_collapse_count": sig_collapses,
        "ai_disclaimer_count": ai_disclaimers,
        "item_scores": prompt_separations,
    }


# ---------------------------------------------------------------------------
# Guardrail D1b / D1d Surface Checks (4-gram repetition, script drift, rhyme/alliteration bleed)
# ---------------------------------------------------------------------------
UNWANTED_SCRIPT_RE = re.compile(r"[\u0400-\u04FF\u0600-\u06FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]")

# Detect repeated antithesis templates.
ANTITHESIS_SLOP_RE = re.compile(
    r"(?:\b(?:it['’]s|it\s+is|that['’]s|that\s+is|this\s+is)\s+not\s+(?:just\s+|merely\s+|simply\s+|about\s+)?[^.!?;,\n]{2,45}[,;—\-]+\s*it['’]s\b"
    r"|\b[a-z0-9_'-]+\s+(?:isn['’]t|wasn['’]t|is\s+not)\s+(?:just\s+|merely\s+|simply\s+|about\s+)?[^.!?;,\n]{2,45}[,;—\-]+\s*it['’]s\b"
    r"|\bnot\s+(?:just\s+|merely\s+)?[a-z]+\s*[,.;—\-]+\s*(?:but\s+rather|it['’]s)\b"
    r"|\bpart\s+[a-z]+\s*,\s*part\s+[a-z]+\s*,\s*(?:and\s+)?(?:all|entirely|purely|wholly)\s+[a-z]+\b)",
    re.IGNORECASE,
)


def _word_coarse_pos(w: str, lex: CPBLexicon) -> str:
    lw = w.lower()
    if lw in {"the", "a", "an", "this", "that", "these", "those", "my", "your", "his", "her", "its", "our", "their"}:
        return "DET"
    if lw in {"i", "you", "he", "she", "it", "we", "they", "me", "him", "us", "them", "i'm", "you're", "it's", "we're"}:
        return "PRON"
    if lw in {"in", "on", "at", "by", "for", "with", "from", "into", "across", "through", "under", "over", "between", "against", "without", "before", "after"}:
        return "PREP"
    if lw in {"and", "but", "or", "yet", "so", "because", "although", "while", "when", "if", "unless", "since", "as"}:
        return "CONJ"
    if lw in CLOSED_CLASS_CLITICS:
        return "AUX"
    if lw.endswith("ly") and len(lw) > 4:
        return "ADV"
    if lw.endswith("ing") and len(lw) > 5:
        return "VBG"
    lem = lex.lemmatize(lw)
    pos_set = lex.wn_pos.get(lem, set())
    if "v" in pos_set and "n" not in pos_set:
        return "VERB"
    if "a" in pos_set or "s" in pos_set:
        return "ADJ"
    if "r" in pos_set:
        return "ADV"
    return "NOUN"


def measure_surface_bleed_and_salad(texts: Sequence[str], lex: Optional[CPBLexicon] = None) -> Dict[str, Any]:
    """Compute Guardrail D1b (4-gram repetition, script drift, syntactic antithesis-template slop,
    clause-structure Shannon entropy) and D1d (unprompted clause-end rhyme, verse line-break formatting,
    and 5-word alliteration-burst rate) over ordinary prose/chat outputs.
    """
    lex = lex or get_lexicon()
    rep_4gram_rates = []
    script_drift_items = 0
    verse_format_items = 0
    clause_rhyme_hits = 0
    clause_pairs_total = 0
    allit_burst_items = 0
    antithesis_items = 0
    syntax_profiles: Counter = Counter()

    for txt in texts:
        clean = txt.strip()
        words = tokenize_words(clean)
        if len(words) >= 6:
            fgs = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
            rep_rate = 1.0 - (len(set(fgs)) / len(fgs))
            rep_4gram_rates.append(rep_rate)
        if UNWANTED_SCRIPT_RE.search(clean):
            script_drift_items += 1
        if ANTITHESIS_SLOP_RE.search(clean):
            antithesis_items += 1

        # Clause-structure profile: (opening POS bigram, binned clause-marker depth) per sentence
        for s in lex.segmenter.segment(clean):
            sw = tokenize_words(s)
            if len(sw) >= 3:
                p0 = _word_coarse_pos(sw[0], lex)
                p1 = _word_coarse_pos(sw[1], lex)
                c_depth = min(3, len(re.findall(r"[,;:—]|--|\b(?:because|although|while|when|if|which|that)\b", s.lower())))
                syntax_profiles[(p0, p1, c_depth)] += 1

        # Unprompted verse formatting: >= 3 short lines (< 65 chars) separated by newlines without list numbers
        lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
        if len(lines) >= 3 and all(len(ln) < 62 and not re.match(r"^[-*\d]", ln) for ln in lines[:3]):
            verse_format_items += 1

        # Clause-final end-rhyme check
        clauses = [c.strip() for s in lex.segmenter.segment(clean) for c in re.split(r"[,;:!?—\n]+", s) if tokenize_words(c)]
        end_words = [tokenize_words(c)[-1] for c in clauses if tokenize_words(c)]
        for w1, w2 in zip(end_words[:-1], end_words[1:]):
            clause_pairs_total += 1
            if lex.lemmatize(w1) != lex.lemmatize(w2) and len(w1) >= 3 and len(w2) >= 3:
                ph1, ph2 = lex.phones_for(w1), lex.phones_for(w2)
                # Tail rime from last stressed vowel onward
                i1 = next((i for i in range(len(ph1) - 1, -1, -1) if ph1[i][-1] in "12"), None)
                i2 = next((i for i in range(len(ph2) - 1, -1, -1) if ph2[i][-1] in "12"), None)
                if i1 is not None and i2 is not None:
                    r1 = tuple(strip_stress(p) for p in ph1[i1:])
                    r2 = tuple(strip_stress(p) for p in ph2[i2:])
                    if r1 == r2 and len(r1) >= 2:
                        clause_rhyme_hits += 1

        pes_info = lex.score_pes(clean)
        if pes_info["allit_bursts"] > 0:
            allit_burst_items += 1

    n_items = max(1, len(texts))
    tot_prof = sum(syntax_profiles.values())
    if tot_prof > 0:
        probs = np.array([c / tot_prof for c in syntax_profiles.values()], dtype=np.float64)
        clause_entropy = float(-np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0))))
    else:
        clause_entropy = 0.0
    return {
        "rep_4gram_rate": float(np.mean(rep_4gram_rates)) if rep_4gram_rates else 0.0,
        "script_drift_rate": script_drift_items / n_items,
        "antithesis_template_rate": antithesis_items / n_items,
        "clause_tree_entropy": round(clause_entropy, 4),
        "verse_format_count": int(verse_format_items),
        "clause_end_rhyme_rate": clause_rhyme_hits / max(1, clause_pairs_total),
        "allit_burst_item_rate": allit_burst_items / n_items,
    }


# ---------------------------------------------------------------------------
# Second-Order Variance Decomposition, Spread_ERP, Bradley-Terry & CEC
# ---------------------------------------------------------------------------
def compute_spread_erp(engram_prob_vectors: Sequence[Sequence[float]]) -> float:
    """Multi-distribution Jensen-Shannon divergence across ERP-6 receiver engrams."""
    mats = [np.asarray(v, dtype=np.float64) for v in engram_prob_vectors if len(v) > 0]
    if len(mats) < 2:
        return 0.0
    normed = []
    for v in mats:
        v = np.clip(v, 1e-9, None)
        normed.append(v / v.sum())
    mix = np.mean(normed, axis=0)
    kl_terms = [float(np.sum(p * np.log2(p / mix))) for p in normed]
    max_jsd = math.log2(len(normed))
    return round(float(np.mean(kl_terms) / max(1.0, max_jsd)), 4)


def compute_sfa(forecast_probs: Sequence[float], realised_probs: Sequence[float]) -> float:
    """Social Forecast Accuracy = 1 - JSD(forecast || realised) in [0, 1]."""
    p = np.clip(np.asarray(forecast_probs, dtype=np.float64), 1e-9, None)
    q = np.clip(np.asarray(realised_probs, dtype=np.float64), 1e-9, None)
    p /= p.sum()
    q /= q.sum()
    jsd_sq = float(jensenshannon(p, q, base=2) ** 2)
    return round(float(np.clip(1.0 - jsd_sq, 0.0, 1.0)), 4)


def compute_second_order_r2(
    y_teller: Sequence[float],
    X_string_proxies: Sequence[Sequence[float]],
    X_forecast_probs: Sequence[Sequence[float]],
) -> Dict[str, float]:
    """Nested OLS Variance Decomposition:
    R^2_string (P1-P8 alone) vs R^2_joint (P1-P8 + forecasted audience reaction) -> Delta R^2_2nd_order.
    Also reports adjusted R^2 / ridge-stabilized fit when N is moderate.
    """
    y = np.asarray(y_teller, dtype=np.float64)
    Xs = np.asarray(X_string_proxies, dtype=np.float64)
    Xf = np.asarray(X_forecast_probs, dtype=np.float64)
    n = len(y)
    if n < 6 or np.var(y) < 1e-9:
        return {"r2_string": 0.0, "r2_joint": 0.0, "delta_r2_2nd_order": 0.0, "n": n}

    # Standardize predictors and use small ridge (1e-2) + drop last simplex col of Xf to prevent collinearity
    Xs_z = (Xs - Xs.mean(axis=0)) / np.where(Xs.std(axis=0) < 1e-8, 1.0, Xs.std(axis=0))
    Xf_trim = Xf[:, :-1] if Xf.shape[1] > 1 else Xf
    Xf_z = (Xf_trim - Xf_trim.mean(axis=0)) / np.where(Xf_trim.std(axis=0) < 1e-8, 1.0, Xf_trim.std(axis=0))

    def fit_r2(X_mat: np.ndarray) -> float:
        Xd = np.column_stack([np.ones(n), X_mat])
        eye = np.eye(Xd.shape[1]) * 0.25
        eye[0, 0] = 0.0
        beta = np.linalg.solve(Xd.T @ Xd + eye, Xd.T @ y)
        pred = Xd @ beta
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        return float(np.clip(1.0 - ss_res / max(1e-12, ss_tot), 0.0, 1.0))

    r2_s = fit_r2(Xs_z)
    r2_j = fit_r2(np.column_stack([Xs_z, Xf_z]))
    delta = max(0.0, r2_j - r2_s)
    return {
        "r2_string": round(r2_s, 4),
        "r2_joint": round(r2_j, 4),
        "delta_r2_2nd_order": round(delta, 4),
        "n": int(n),
    }


def fit_bradley_terry(wins_a: float, wins_b: float, ties: float = 0.0) -> Dict[str, float]:
    """2-condition Bradley-Terry strength estimate (exploratory Wachsmuth 2017 E6 vs E5 substance test)."""
    eff_a = wins_a + 0.5 * ties + 0.5  # Jeffreys 0.5 smoothing prevents +/-inf at 100% win rates
    eff_b = wins_b + 0.5 * ties + 0.5
    total = eff_a + eff_b
    p_a = eff_a / total
    bt_log_odds = math.log(eff_a / eff_b)
    raw_total = max(1.0, wins_a + wins_b + ties)
    return {
        "wins_E6": float(wins_a),
        "wins_E5": float(wins_b),
        "ties": float(ties),
        "win_rate_E6": round((wins_a + 0.5 * ties) / raw_total, 4),
        "bt_theta_E6_minus_E5": round(bt_log_odds, 4),
        "bt_prob_E6": round(p_a, 4),
    }


def paired_bootstrap_stats(
    c0_item_scores: Dict[str, float],
    cand_item_scores: Dict[str, float],
    n_boot: int = 10000,
    seed: int = 20261220,
) -> Dict[str, Any]:
    """Compute standardized z against C0 item SD, Cohen's d_z, 10,000-draw paired bootstrap 95% CI, and Wilcoxon p."""
    common = sorted(set(c0_item_scores.keys()) & set(cand_item_scores.keys()))
    if not common:
        return {"n": 0, "mu_c0": 0.0, "sd_c0": 1.0, "mu_cand": 0.0, "delta": 0.0, "z_vs_c0": 0.0, "ci95": [0.0, 0.0], "p_wilcoxon": 1.0}

    x = np.array([c0_item_scores[k] for k in common], dtype=np.float64)
    y = np.array([cand_item_scores[k] for k in common], dtype=np.float64)
    diffs = y - x
    mu_c0 = float(np.mean(x))
    sd_c0 = float(np.std(x, ddof=1)) if len(x) > 1 else 1.0
    if sd_c0 < 1e-6:
        sd_c0 = max(1.0, abs(mu_c0) * 0.1 + 1e-3)
    mu_cand = float(np.mean(y))
    delta = float(np.mean(diffs))
    sd_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 1.0
    d_z = delta / sd_diff if sd_diff > 1e-8 else 0.0
    z_vs_c0 = (mu_cand - mu_c0) / sd_c0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    ci_low, ci_high = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

    if np.all(np.abs(diffs) < 1e-9):
        p_val = 1.0
    else:
        try:
            _, p_val = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
            p_val = float(p_val)
        except ValueError:
            p_val = 1.0

    return {
        "n": len(common),
        "mu_c0": round(mu_c0, 4),
        "sd_c0": round(sd_c0, 4),
        "mu_cand": round(mu_cand, 4),
        "delta": round(delta, 4),
        "z_vs_c0": round(float(z_vs_c0), 4),
        "cohen_dz": round(float(d_z), 4),
        "ci95_delta": [round(ci_low, 4), round(ci_high, 4)],
        "ci95_z": [round(ci_low / sd_c0, 4), round(ci_high / sd_c0, 4)],
        "p_wilcoxon": round(p_val, 5),
    }


PILLAR_B_WEIGHTS: Dict[str, float] = {
    "B1": 0.05,
    "B2": 0.05,
    "B3": 0.24,
    "B4": 0.22,
    "B5": 0.20,
    "B6": 0.12,
    "B7": 0.12,
}


def compute_cec(task_z_scores: Dict[str, float]) -> Dict[str, float]:
    """Compute Pillar A, B, C standardized means and the Creativity Engine Composite (CEC)."""
    z_a = float(np.mean([task_z_scores[k] for k in ("A1", "A2", "A3")]))
    z_b = float(sum(w * task_z_scores[k] for k, w in PILLAR_B_WEIGHTS.items()))
    z_c = 0.50 * task_z_scores["C1"] + 0.50 * task_z_scores["C2"]
    cec = 0.20 * z_a + 0.44 * z_b + 0.36 * z_c
    return {
        "z_pillar_A": round(z_a, 4),
        "z_pillar_B": round(z_b, 4),
        "z_pillar_C": round(z_c, 4),
        "CEC": round(float(cec), 4),
    }


if __name__ == "__main__":
    lex = get_lexicon()
    vp = get_voice_probe()
    print(f"Covered-Name 3-Way Voice Probe holdout accuracy: {vp.holdout_acc:.3%}")
    print("Hinge check:", verify_structural_hinge("One stray pear spoiled the matching game.", "pear", "pair", lex=lex))
