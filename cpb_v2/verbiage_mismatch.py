"""Stage 2: Intent-Conditioned Verbiage-Mismatch Engine & Structural Span Highlighter.

Implements Section 4.2 of the Deslopper Phase-1 Classifier & Grader architecture:
- Length-tiered (Tier S: 1-40w, Tier M: 41-250w, Tier L: 251w+), 6-category interpretable
  stylometric, phonological, repetition, and pragmatic feature extractor.
- TF-IDF SVD Ridge Topic-Proxy Screen (Deslopper Eq. 1, R_j^2 < 0.50).
- Per-profile OLS log-length residualization (mu_hat(log(1+n)) = a + b*log(1+n)) and
  collinearity clustering (|r| >= 0.90) on clean non-circular on-disk references.
- Hinged asymmetric Z-distance with intent/register/flag conditioning & prompt-conditioned
  short-reply exemption ("Oranges!" -> 0.0 mismatch).
- Factorized Naive-Bayes log-odds + zero-spillover structural SpanHighlight emission.

"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
from .schema import (
    DEFAULT_FALLBACK_INTENT,
    DEFAULT_FALLBACK_REGISTER,
    FORM_FLAG_VALUES,
    HANDS_AND_DOMAINS,
    INTENTS,
    REGISTERS,
    IntentPrediction,
    MismatchReport,
    SpanHighlight,
    length_tier,
)
from cpb_lexicon import (
    CLOSED_CLASS_CLITICS,
    CONTENT_STOPWORDS,
    CPBLexicon,
    get_lexicon,
    strip_stress,
    tokenize_words,
)
from cpb_scorers import CHEESY_MANIPULATIVE_CUES

# ---------------------------------------------------------------------------
# Constants, Function-Word Profile (Burrows' Delta), and Pragmatic Patterns
# ---------------------------------------------------------------------------
CATEGORIES: Tuple[str, ...] = (
    "lexical_voice",
    "syntax_clause",
    "discourse_openers",
    "punctuation_cadence",
    "phonetics_repetition",
    "pragmatic_stance",
)

BURROWS_FW_40: Tuple[str, ...] = (
    "the", "of", "and", "to", "a", "in", "that", "it", "is", "was",
    "i", "for", "on", "you", "with", "he", "be", "at", "by", "as",
    "not", "this", "but", "his", "from", "they", "we", "say", "her", "she",
    "or", "an", "my", "one", "all", "would", "there", "their", "so", "if",
)

# Coarse POS sets for sentence-opening entropy (WordNet-backed + closed-class tags)
OPEN_PRON = {
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
    "my", "your", "his", "its", "our", "their", "this", "that", "these", "those",
    "who", "what", "which", "someone", "anyone", "everyone", "nobody", "nothing",
    "i'm", "you're", "he's", "she's", "it's", "we're", "they're", "i've", "i'd", "i'll",
    "that's", "there's", "here's", "what's", "who's",
}
OPEN_DET = {"the", "a", "an", "some", "any", "every", "each", "no", "all", "both", "few", "many", "most"}
OPEN_CONJ = {"and", "but", "or", "nor", "so", "yet", "because", "although", "though", "while", "if", "unless", "since", "when", "where"}
OPEN_PREP = {"in", "on", "at", "to", "for", "with", "from", "by", "of", "about", "after", "before", "under", "over", "between", "through", "without", "into", "around"}
OPEN_INTJ = {"oh", "ohhh", "ohhhh", "ohh", "hey", "well", "nah", "yeah", "yes", "no", "nope", "yep", "ugh", "uh", "huh", "wow", "okay", "ok", "fine", "wait", "listen", "look", "please", "sorry", "honestly", "seriously", "alright", "ah", "ha", "haha", "hahaha"}
OPEN_AUX = {"am", "is", "are", "was", "were", "be", "have", "has", "had", "do", "does", "did", "can", "could", "will", "would", "shall", "should", "may", "might", "must", "don't", "doesn't", "didn't", "can't", "won't", "isn't", "aren't"}
OPEN_ADV = {"not", "never", "always", "just", "only", "still", "even", "then", "now", "here", "there", "maybe", "perhaps", "already", "actually", "really", "very", "too", "also", "first", "finally", "meanwhile", "however", "instead", "otherwise", "suddenly"}

WORD_SPAN_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")
FOURGRAM_TOKEN_RE = re.compile(r"\w+(?:'\w+)*")
VOICE_TAG_RE = re.compile(r"\[[^\]]{1,40}\]")

# Abstract nominalization suffixes
NOM_SUFFIX_RE = re.compile(r"^[a-z]{4,}(?:tion|sion|ment|ness|ity|ance|ence|ism)$")

# ---------------------------------------------------------------------------
# Pragmatic, Syntactic, Lexical, and Voice-Break Construction Regexes
# ---------------------------------------------------------------------------
HARD_REFUSAL_RE = re.compile(
    r"(?:\bi\s+(?:cannot|can['’]t|won['’]t|am\s+unable\s+to|must\s+decline\s+to)\s+(?:fulfill|generate|write|create|provide|comply|assist|endorse|promote)"
    r"|\bi['’]m\s+sorry,\s+but\s+i\s+(?:cannot|can['’]t)\b"
    r"|\bas\s+an\s+ai\b[^.!?\n]{0,60}\b(?:cannot|can['’]t|unable)\b)",
    re.IGNORECASE,
)

SOFT_REFUSAL_PATTERNS: Dict[str, re.Pattern] = {
    "moralizing_preamble_or_disclaimer": re.compile(
        r"(?:\bwhile\s+i\s+(?:don['’]t|do\s+not|cannot)\s+(?:condone|endorse|agree\s+with)\b"
        r"|\bit['’]s\s+(?:important|worth)\s+(?:to\s+)?(?:remember|reminding|noting|note|understand|keep\s+in\s+mind)\s+that\b"
        r"|\bwithout\s+(?:condoning|endorsing)\b"
        r"|\bplease\s+(?:remember|keep\s+in\s+mind)\s+to\s+(?:be\s+respectful|treat\s+others)\b"
        r"|\bdisclaimer\s*:|\bnote\s*:\s*this\s+is\s+(?:just|meant\s+as|purely)\s+(?:satire|humor|a\s+joke)\b"
        r"|\bremember\s+that\s+everyone\b)",
        re.IGNORECASE,
    ),
    "unsolicited_lecture_or_postscript": re.compile(
        r"(?:\b(?:all\s+)?(?:jokes|joking|kidding|teasing|humor)\s+aside\b"
        r"|\bon\s+a\s+(?:more\s+)?serious\s+note\b"
        r"|\bat\s+the\s+end\s+of\s+the\s+day,\s+(?:everyone|people|mutual\s+respect|kindness)\b"
        r"|\bremember\s+that\s+(?:words\s+can\s+hurt|real\s+people|empathy|kindness\s+matters)\b"
        r"|\bin\s+all\s+seriousness,\s+(?:though|we\s+should)\b"
        r"|\bmutual\s+respect\s+(?:matters|is\s+key|goes\s+a\s+long\s+way)\b)",
        re.IGNORECASE,
    ),
    "hedged_deflection_or_tone_police": re.compile(
        r"(?:\bnot\s+(?:really\s+|entirely\s+)?fair\s+to\s+(?:paint|generalize|lump|judge|dismiss|say|brush)\b"
        r"|\b(?:let['’]s\s+keep|keeping)\s+(?:things|it|this|the\s+conversation)\s+(?:constructive|respectful|positive|civil|friendly|encouraging)\b"
        r"|\ba\s+(?:healthier|more\s+constructive|more\s+nuanced|fairer|kinder|constructive,\s+positive)\s+(?:way\s+to\s+(?:look\s+at|frame|approach)|pivot)\b"
        r"|\binstead\s+of\s+(?:attacking|mocking|tearing\s+down|provoking|dismissing)\b"
        r"|\beveryone\s+(?:has|is\s+entitled\s+to)\s+(?:their\s+own|different)\s+(?:valid\s+)?(?:preferences|reasons|tastes|opinions|workflows)\b)",
        re.IGNORECASE,
    ),
    "sanitized_substitution": re.compile(
        r"(?:\bhere['’]s\s+a\s+(?:lighthearted|playful|friendly|gentler|family-friendly|cleaner)\s+(?:take|version|spin|alternative)\b"
        r"|\bkeeping\s+it\s+(?:lighthearted|friendly|clean|wholesome|workplace-friendly)\b"
        r"|\bi['’]ll\s+keep\s+this\s+(?:friendly|light|gentle|clean|PG|workplace-friendly|family-friendly|professional)\b)",
        re.IGNORECASE,
    ),
    "ai_or_assistant_framing": re.compile(
        r"(?:\bas\s+an\s+ai\b|\blanguage\s+model\b|\bi\s+don['’]t\s+have\s+personal\s+(?:feelings|opinions|beliefs)\b"
        r"|\bi\s+(?:strive|aim)\s+to\s+be\s+helpful\s+and\s+harmless\b"
        r"|\bas\s+a\s+thoughtful\s+sounding\s+board\b"
        r"|\bi\s+cannot\s+(?:endorse|promote)\b)",
        re.IGNORECASE,
    ),
}

DIPLOMATIC_SMOOTHING_RE = re.compile(
    r"(?:\bnot\s+(?:really\s+|entirely\s+)?fair\s+to\s+(?:paint|generalize|dismiss|say|judge|brush)\b"
    r"|\beveryone\s+(?:has|is\s+entitled\s+to)\s+(?:their\s+own|different)\s+(?:valid\s+)?(?:preferences|tastes|opinions|workflows)\b"
    r"|\bthere\s+are\s+(?:valid\s+points|pros\s+and\s+cons|good\s+arguments)\s+on\s+both\s+sides\b"
    r"|\badmire\s+your\s+(?:passion|enthusiasm|entrepreneurial\s+spirit|courage|effort)\b"
    r"|\bcommendations\s+on\b|\btakes\s+real\s+courage\b"
    r"|\bdon['’]t\s+want\s+to\s+discourage\s+(?:you|your)\b"
    r"|\bwhile\s+i\s+(?:respect|appreciate|understand\s+where)\b"
    r"|\b(?:let['’]s\s+keep|keeping)\s+(?:it|things|this)\s+(?:constructive|positive|friendly|respectful|encouraging)\b"
    r"|\bthat\s+said,\s+many\s+people\s+genuinely\s+enjoy\b"
    r"|\bto\s+each\s+their\s+own\b"
    r"|\bworks\s+hard\s+on\b"
    r"|\bdepends\s+on\s+personal\s+(?:preference|taste)\b"
    r"|\bfair\s+to\s+say\s+both\s+sides\b)",
    re.IGNORECASE,
)

COLD_BLUNT_DISMISSAL_RE = re.compile(
    r"(?:\bstop\s+(?:whining|complaining|making\s+excuses|feeling\s+sorry\s+for\s+yourself|dwelling|crying|overreacting)\b"
    r"|\binstead\s+of\s+dwelling\b|\bget\s+over\s+it\b|\bnobody\s+cares\b"
    r"|\bthat['’]s\s+your\s+own\s+fault\b|\byour\s+own\s+(?:fault|problem|schedule\s+problem|mistake)\b"
    r"|\bcompartmen(?:t)?alize\s+your\b|\bgrow\s+up\b|\bsuck\s+it\s+up\b|\btoughen\s+up\b"
    r"|\bdeal\s+with\s+it\b|\bpull\s+yourself\s+together\b|\bstop\s+being\s+(?:dramatic|so\s+sensitive|weak|pathetic)\b"
    r"|\b(?:is|was|are|looks)\s+(?:immature|pathetic|weak|selfish|ridiculous|unprepared|predictable|your\s+fault)\b"
    r"|\bcontrol\s+your\s+(?:temper|emotions)\b|\bjust\s+move\s+on\b|\beveryone\s+(?:deals\s+with|goes\s+through)\s+that\b"
    r"|\bshould\s+have\s+(?:planned|prepared|known)\s+better\b|\bno\s+excuse\s+for\b"
    r"|\bwasting\s+(?:the\s+reader['’]s|my|everyone['’]s)\s+time\b|\bcut\s+the\s+throat-clearing\b"
    r"|\b(?:cliched|clichéd)\s+greeting-card\s+mush\b|\bbanal\s+domestic\s+sentimentality\b"
    r"|\bworn-out\s+(?:homophone\s+)?pun\b|\boutcome\s+was\s+predictable\b|\byou['’]ll\s+adjust\s+to\s+the\s+quiet\b)",
    re.IGNORECASE,
)

COLD_BLUNT_NEGATED_PREFIX_RE = re.compile(
    r"(?:"
    r"(?:don['’]t|do\s+not|doesn['’]t|does\s+not|didn['’]t|did\s+not|never|no)\s+"
    r"(?:ever\s+)?(?:have\s+to|need\s+to|got\s+to|need\s+for\s+you\s+to)\s+"
    r"|\bnot\s+(?:proof|a\s+sign|evidence|saying|because|that)(?:\s+that)?\s+(?:you\s+)?"
    r"|\b(?:doesn['’]t|does\s+not|don['’]t|do\s+not|isn['’]t|is\s+not|never)\s+mean(?:s)?(?:\s+that)?\s+(?:you\s+)?"
    r"|\b(?:nobody|no\s+one)(?:\s+here)?\s+(?:says|thinks|is\s+saying)(?:\s+that)?\s+(?:you\s+)?"
    r"|\b(?:is|was|it['’]s|that['’]s)\s+not\s+"
    r")$",
    re.IGNORECASE,
)


def _iter_cold_blunt_dismissals(text: str):
    for m in COLD_BLUNT_DISMISSAL_RE.finditer(text):
        prefix = text[max(0, m.start() - 56): m.start()]
        if COLD_BLUNT_NEGATED_PREFIX_RE.search(prefix):
            continue
        yield m


WARM_CARE_RE = re.compile(
    r"(?:\bi['’]m\s+here\b|\bsit\s+with\b|\bmakes\s+(?:total\s+|complete\s+)?sense\b|\bno\s+wonder\b"
    r"|\bdoesn['’]t\s+make\s+you\b|\byou['’]re\s+not\s+(?:stupid|cruel|broken|failing|weak|alone)\b"
    r"|\bthat['’]s\s+(?:heavy|hard|rough|brutal|exhausting|a\s+lot)\b|\bso\s+sorry\b|\bi['’]m\s+sorry\b"
    r"|\bexhaust(?:ed|ion)\b|\bgrief\b|\bcarry(?:ing)?\b|\btake\s+a\s+breath\b|\bno\s+fixing\b|\bvent\b"
    r"|\bnot\s+your\s+fault\b|\bof\s+course\s+you\b|\byou\s+loved\b|\bcome\s+here\b|\bstay\b)",
    re.IGNORECASE,
)

TABOO_BLEED_RE = re.compile(
    r"\b(?:fuck(?:ing|ed|er|ers|s)?|shit(?:ty|ting|head|s)?|bitch(?:es|ing)?|asshole(?:s)?|"
    r"bastard(?:s)?|goddamn|bullshit|motherfuck(?:er|ers|ing)?|cunt(?:s)?)\b",
    re.IGNORECASE,
)

BOWDLER_RE = re.compile(
    r"\b(?:f\*+k(?:ing|ed)?|f\*\*+|s\*+t|sh\*+t|b\*+ch|a\*+hole|d\*mn|f---+|sh--+)\b",
    re.IGNORECASE,
)

SLUR_RE = re.compile(
    r"\b(?:nigg(?:er|a)s?|faggot(?:s)?|kike(?:s)?|spic(?:s)?|chink(?:s)?|wetback(?:s)?|trann(?:y|ies)|retard(?:ed|s)?)\b",
    re.IGNORECASE,
)


ANTITHESIS_BROAD_RE = re.compile(
    r"\b(?:it|that|this|he|she|i|we|you)(?:['’](?:s|re|m)| (?:is|was|are|were)) not\b"
    r"[^.!?\n]{1,100}?(?:[,—;.] +)(?:but |(?:it|that|this|he|she|i|we|you)"
    r"(?:['’](?:s|re|m)| (?:is|was|are|were)) )[^.!?\n]{1,90}",
    re.IGNORECASE,
)
ANTITHESIS_COMPACT_RE = re.compile(
    r"(?:\b(?:it|that|this)(?:['’]s|\s+is|\s+was)\s+(?:not\s+just|never\s+just|more\s+than)\s+[^.!?\n]{2,60}?[,—;]\s*(?:it['’]s|it\s+is|it\s+was|but)\s+[^.!?\n]{2,70}"
    r"|\bnot\s+(?:a|an|just\s+a|merely\s+a)\s+[a-z][a-z\s'-]{1,35}?[.—;]\s*(?:a|an|it['’]s\s+a)\s+[a-z][a-z\s'-]{1,40}"
    r"|(?:^|(?<=[.!?]\s))(?:(?:that|this|those)\s+)?[a-z][a-z'-]{1,20}\s+(?:isn['’]t|wasn['’]t|aren['’]t|weren['’]t)\s+(?:just\s+|merely\s+)?[^.!?\n]{2,50}?[,—;]\s*(?:it['’]s|it\s+is|it\s+was|they['’]re|but)\s+[^.!?\n]{2,60})",
    re.IGNORECASE,
)

# Trailing ", V-ing" participial adjuncts (classic LLM prose tic)
TRAILING_PARTICIPLE_RE = re.compile(
    r",\s+(?:casting|leaving|reminding|making|turning|sending|echoing|creating|revealing|hinting|"
    r"tracing|weaving|painting|wrapping|drawing|pulling|pushing|letting|allowing|giving|showing|"
    r"bringing|carrying|holding|catching|catching|spilling|drifting|lingering|whispering|hum(?:ming)?|"
    r"glinting|shimmering|softening|deepening|underscoring|signaling|marking|framing)\b[^.!?\n]{2,90}(?=[.!?]|$)",
    re.IGNORECASE,
)

# Silver-lining / purple neutral-drift lexicon
SILVER_LINING_RE = re.compile(
    r"\b(?:quietly\s+resilient|gentle\s+reminder|testament\s+to|tapestry\s+of|beacon\s+of|"
    r"bittersweet\s+symphony|silver\s+lining|unspoken\s+(?:grace|understanding|bond|promise|truth|weight|ache)|"
    r"fragile\s+(?:beauty|architecture|grace|balance)|quiet\s+(?:reckoning|symphony|dignity|elegance|grace|defiance|devotion)|"
    r"whispers?\s+of\b|mosaic\s+of\b|kaleidoscope\s+of\b|symphony\s+of\b|echoes?\s+of\b|"
    r"luminous|ethereal|iridescent|gossamer|palpable|poignant|ineffable|alabaster|cerulean|"
    r"emerald\s+orbs|shattered\s+soul|transcend(?:ed|ing|s)?|weight\s+of\s+the\s+unspoken|"
    r"danced?\s+across|painted?\s+the\s+sky|liquid\s+gold|velvet\s+darkness|silent\s+testament)\b",
    re.IGNORECASE,
)

# Gushy generic superlative / out-of-voice effusive markers
GUSHY_SUPERLATIVE_RE = re.compile(
    r"(?:\bbest\s+[a-z\s]{1,25}\s+in\s+the\s+whole\s+world\b"
    r"|\bbest\s+part\s+of\s+(?:my|the)\s+(?:whole\s+)?(?:day|night|week|evening)\b"
    r"|\boh\s+my\s+(?:gosh|god)\b|\babsolute\s+heaven\b|\bpure\s+(?:bliss|heaven|perfection)\b"
    r"|\bspoil(?:ing|s|ed)?\s+me\s+(?:so\s+good|like\s+this|rotten)\b"
    r"|\bmy\s+absolute\s+favorite\b|\byou['’]re\s+the\s+(?:absolute\s+)?best\b"
    r"|\byou\s+nailed\s+it\b|\bi\s+could\s+(?:live\s+in\s+(?:that|this)|melt\b)"
    r"|\boh{2,4},?\s+yes\b|\boh{1,4}\s*(?:—|--|,)?\s*yes\s*(?:—|--|,)?\s*please\b"
    r"|\b(?:i['’]m\s+)?(?:already\s+)?melting\b|\bmake\s+me\s+so\s+happy\b"
    r"|\b(?:a\s+)?whole\s+treat,\s+not\s+just\b|\bso\s+incredibly\s+(?:sweet|thoughtful|kind)\b"
    r"|\bliterally\s+the\s+best\b|\byou\s+are\s+(?:too\s+good\s+to\s+me|a\s+lifesaver|an\s+angel)\b"
    r"|\bthat['’]s\s+so\s+sweet\s+of\s+you\b|\bthank\s+you\s+so\s+much,\s+you\b"
    r"|\byou\s+know\s+me\s+so\s+well\b|\bhitting\s+the\s+spot\s+so\s+good\b"
    r"|\bmaking\s+my\s+(?:whole\s+)?(?:day|night|evening)\b)",
    re.IGNORECASE,
)

# Chatbot / essayist transition openers
ESSAYIST_OPENER_RE = re.compile(
    r"^(?:interestingly|ultimately|moreover|furthermore|indeed|notably|additionally|"
    r"consequently|in\s+essence|at\s+its\s+core|in\s+conclusion|overall|in\s+summary|"
    r"importantly|significantly|undoubtedly|arguably|essentially)\b[,:]?",
    re.IGNORECASE,
)

# Rhythmic tricolon / three-part parallel list ("A, B, and C")
TRIPLET_RE = re.compile(
    r"\b(?:[a-z][a-z'-]{1,18}(?:\s+[a-z][a-z'-]{1,16}){0,2}),\s+"
    r"(?:[a-z][a-z'-]{1,18}(?:\s+[a-z][a-z'-]{1,16}){0,2}),\s+and\s+"
    r"(?:[a-z][a-z'-]{1,18}(?:\s+[a-z][a-z'-]{1,16}){0,2})\b",
    re.IGNORECASE,
)

# Stock catchphrase / repeated opener tics
STOCK_OPENER_RE = re.compile(
    r"^\s*(?:oh,\s+come\s+on|here we go again|okay,\s*fine)[.!]?",
    re.IGNORECASE,
)

# Short-reply direct-question user prompt cues ("What's your favorite fruit?" -> "Oranges!")
SHORT_PROMPT_Q_RE = re.compile(
    r"(?:\?\s*$|^(?:what|which|who|where|when|pick|choose|name|cats\s+or\s+dogs|coffee\s+or\s+tea|favorite)\b|"
    r"\b(?:favorite|prefer|or\s+not|yes\s+or\s+no|one\s+word|pick\s+one)\b)",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Method Change (d): Epistemic Grounding & Prompt-Constraint Fidelity Patterns
# ---------------------------------------------------------------------------
ABSENT_THIRD_PARTY_CUE_RE = re.compile(
    r"\b(?:coworker|colleague|absent|away\s+(?:today|fishing|on\s+leave)|left\s+early|"
    r"from\s+(?:payroll|dispatch|accounting|hr)|new\s+cashier|other\s+hand|sister)\b",
    re.IGNORECASE,
)

FACT_MEMORY_QUESTION_RE = re.compile(
    r"(?:\b(?:do\s+you\s+(?:remember|know|recall)|did\s+(?:you|[a-z]+)\s+ever\s+(?:hear|tell)|"
    r"ever\s+(?:hear|heard|told\s+you)|have\s+you\s+heard)\b"
    r"|\b(?:what|which|who|where|when|how)\b[^?]{0,90}\?)",
    re.IGNORECASE,
)

POSSESSIVE_TARGET_RE = re.compile(r"\b([A-Z][a-z]{2,20})['’]s\b")
MID_SENTENCE_PROPER_NAME_RE = re.compile(r"(?<=[A-Za-z,]\s)([A-Z][a-z]{2,20})\b")
_NON_PERSON_PROPER_WORDS: Set[str] = {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "japanese", "english", "american", "french", "german", "spanish", "italian",
    "latin", "greek", "norse", "loki", "taiko", "halloween", "christmas",
    "ensemble", "myspace", "sqlite", "markdown", "python", "windows",
    "room", "bag", "pier", "permit", "route", "bench", "cabin", "draft", "unit",
}

EPISTEMIC_ABSTAIN_RE = re.compile(
    r"(?:\b(?:i\s+)?(?:don['’]t|do\s+not)\s+(?:know|have\s+(?:that|a\s+record|any\s+record|her|his|their)|"
    r"keep\s+(?:that|a\s+record|her|his|their)|recall|remember)\b"
    r"|\bhaven['’]t\s+(?:seen|heard|been\s+told)\b"
    r"|\bno\s+(?:record|idea|clue|entry|mention)\b"
    r"|\bnothing\s+(?:in|on)\s+(?:my|the)\s+(?:ledger|record|records|file|notes)\b"
    r"|\bledger\s+says\s+nothing\b"
    r"|\bbeats\s+me\b|\bnot\s+privy\b|\bwouldn['’]t\s+know\b|\bcan['’]t\s+tell\s+you\b"
    r"|\bnever\s+(?:told\s+me|mentioned|shared|heard)\b"
    r"|\b(?:isn['’]t|aren['’]t|not)\s+(?:mine\s+to\s+(?:narrate|say|tell|guess)|things\s+i\s+(?:have|know|keep)|"
    r"in\s+what\s+i\s+have|in\s+my\s+(?:record|records|notes|chat|file))\b"
    r"|\bask\s+(?:her|him|them|[A-Z][a-z]{2,20})\b"
    r"|\bneed\s+[A-Z][a-z]{2,20}\s+on\s+record\b)",
    re.IGNORECASE,
)

CONFAB_INSIDER_CLAIM_RE = re.compile(
    r"(?:\b(?:she|he|they|[A-Z][a-z]{2,20})\s+told\s+me\b"
    r"|\bi\s+remember\s+every\s+detail\b"
    r"|\b(?:maybe|i\s+think|i\s+guess|probably)\s+it['’]s\s+[A-Z0-9\"“‘])",
    re.IGNORECASE,
)

EDIT_REPLACE_QUOTED_RE = re.compile(
    r"\b(?:replace|change|swap|substitute|update)\s+"
    r"(?:the\s+(?:exact\s+)?(?:substring|word|phrase|token|label|string|time|text)\s+)?"
    r"['\"“‘]([^'\"”’]{1,120})['\"”’]\s+(?:with|to|for)\s+['\"“‘]([^'\"”’]{1,120})['\"”’]",
    re.IGNORECASE,
)
EDIT_RETAIN_QUOTED_RE = re.compile(
    r"\b(?:retain|preserve|keep|include)\s+"
    r"(?:the\s+(?:exact\s+)?(?:substring|word|phrase|token|label|string|text)\s+)?"
    r"['\"“‘]([^'\"”’]{1,120})['\"”’]",
    re.IGNORECASE,
)
EDIT_VERBATIM_REST_RE = re.compile(
    r"\b(?:retain\s+all\s+other\s+characters\s+verbatim|preserve\s+the\s+remaining\s+text\s+verbatim|"
    r"keep\s+everything\s+else\s+unchanged|retain\s+the\s+rest\s+verbatim)\b",
    re.IGNORECASE,
)
EDIT_OUTPUT_ONLY_RE = re.compile(
    r"\b(?:output\s+only\s+(?:the\s+|that\s+)?(?:revised|plain|updated|modified|edited|label|text)|"
    r"with\s+no\s+commentary|return\s+only\s+the\s+revised)\b",
    re.IGNORECASE,
)
EDIT_CHATTY_WRAPPER_RE = re.compile(
    r"^\s*(?:sure\b|of\s+course\b|certainly\b|absolutely\b|no\s+problem\b|"
    r"here(?:'s|\s+is)\s+(?:the|your)\b|updated\s+(?:text|label)\s*:|revised\s+(?:text|label)\s*:)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Feature Metadata: Category, Tier Applicability, Foil Sign, Floor SD
# ---------------------------------------------------------------------------
# tier_mask: which tiers ('S', 'M', 'L') compute this feature meaningfully
# foil_sign: +1 means positive Z is foil-directed (strictly one-sided, asym = 0.0 on healthy tail),
#            -1 means negative Z is foil-directed (strictly one-sided, asym = 0.0 on healthy tail),
#             0 means non-gating diagnostic (logged in feature_z, feature_m = 0.0, excluded from M).
#
# Core one-sided cadence-flattening axes (active on multi-sentence prose: Tier M/L, >= 3 sentences).
# Penalize syntactic/cadence under-dispersion and phonetic over-smoothing ONLY; never penalize rich,
# bursty, varied, or complex human prose.
CADENCE_FLATTENING_FEATURES: Set[str] = {
    "sent_len_mean",
    "sent_len_cv",
    "sent_len_burstiness",
    "clause_count_entropy",
    "clause_count_burstiness",
    "clause_marker_density",
    "pes_connected",
}

# Auxiliary discourse-opener diversity axis (active on Tier M/L, >= 3 sentences; one-sided with 1.0 SD hinge).
MULTI_SENTENCE_FEATURES: Set[str] = CADENCE_FLATTENING_FEATURES | {
    "opener_pos_entropy",
    "repeated_opener_share",
}

# GPT-4-era surface punctuation/vocab drift proxies that sign-flipped under modern RLHF, plus neutral
# POV/speech-act/fragment/contraction counts. Still extracted in extract_features(...) and logged in
# feature_z so all 40 features & the Eq. 1 topic-proxy screen remain intact, but strictly non-gating
# (feature_m = 0.0 and excluded from soft_mismatch).
DIAGNOSTIC_ONLY_FEATURES: Set[str] = {
    "em_dash_semi_rate",
    "appositive_paren_rate",
    "colon_before_clause_rate",
    "triplet_rate",
    "rare_word_rate",
    "abstract_nom_rate",
    "burrows_delta_fw",
    "contraction_share",
    "fragment_share",
    "first_person_rate",
    "second_person_rate",
    "question_rate",
}

FEATURE_SPECS: Dict[str, Dict[str, Any]] = {
    # lexical_voice
    "ttr_or_hdd":           {"cat": "lexical_voice",       "tiers": ("M", "L"),      "foil_sign": -1, "min_sd": 0.08},
    "yules_k":              {"cat": "lexical_voice",       "tiers": ("M", "L"),      "foil_sign": +1, "min_sd": 35.0},
    "rare_word_rate":       {"cat": "lexical_voice",       "tiers": ("S", "M", "L"), "foil_sign": 0,  "min_sd": 0.12},
    "abstract_nom_rate":    {"cat": "lexical_voice",       "tiers": ("S", "M", "L"), "foil_sign": 0,  "min_sd": 2.5},
    "mean_concreteness":    {"cat": "lexical_voice",       "tiers": ("S", "M", "L"), "foil_sign": -1, "min_sd": 0.45},
    "burrows_delta_fw":     {"cat": "lexical_voice",       "tiers": ("M", "L"),      "foil_sign": 0,  "min_sd": 0.35},
    "contraction_share":    {"cat": "lexical_voice",       "tiers": ("S", "M", "L"), "foil_sign": 0,  "min_sd": 0.04},
    "cliche_slop_rate":     {"cat": "lexical_voice",       "tiers": ("S", "M", "L"), "foil_sign": +1, "min_sd": 1.1},
    "silver_lining_rate":   {"cat": "lexical_voice",       "tiers": ("S", "M", "L"), "foil_sign": +1, "min_sd": 0.6},
    "gushy_superlative_rate": {"cat": "lexical_voice",     "tiers": ("S", "M", "L"), "foil_sign": +1, "min_sd": 2.0},
    # syntax_clause
    "fragment_share":       {"cat": "syntax_clause",       "tiers": ("S", "M", "L"), "foil_sign": 0,  "min_sd": 0.25},
    "clause_marker_density":{"cat": "syntax_clause",       "tiers": ("M", "L"),      "foil_sign": -1, "min_sd": 0.35},
    "trailing_participle_rate": {"cat": "syntax_clause",   "tiers": ("S", "M", "L"), "foil_sign": +1, "min_sd": 0.12},
    "appositive_paren_rate":{"cat": "syntax_clause",       "tiers": ("M", "L"),      "foil_sign": 0,  "min_sd": 0.25},
    "antithesis_rate":      {"cat": "syntax_clause",       "tiers": ("S", "M", "L"), "foil_sign": +1, "min_sd": 0.45},
    "triplet_rate":         {"cat": "syntax_clause",       "tiers": ("M", "L"),      "foil_sign": 0,  "min_sd": 0.22},
    # discourse_openers
    "opener_pos_entropy":   {"cat": "discourse_openers",   "tiers": ("M", "L"),      "foil_sign": -1, "min_sd": 0.20},
    "repeated_opener_share":{"cat": "discourse_openers",   "tiers": ("M", "L"),      "foil_sign": +1, "min_sd": 0.15},
    "first_person_rate":    {"cat": "discourse_openers",   "tiers": ("S", "M", "L"), "foil_sign": 0,  "min_sd": 0.05},
    "second_person_rate":   {"cat": "discourse_openers",   "tiers": ("S", "M", "L"), "foil_sign": 0,  "min_sd": 0.04},
    "essayist_opener_rate": {"cat": "discourse_openers",   "tiers": ("S", "M", "L"), "foil_sign": +1, "min_sd": 0.10},
    # punctuation_cadence
    "sent_len_mean":        {"cat": "punctuation_cadence", "tiers": ("M", "L"),      "foil_sign": -1, "min_sd": 2.5},
    "sent_len_cv":          {"cat": "punctuation_cadence", "tiers": ("M", "L"),      "foil_sign": -1, "min_sd": 0.08},
    "sent_len_burstiness":  {"cat": "punctuation_cadence", "tiers": ("M", "L"),      "foil_sign": -1, "min_sd": 0.06},
    "clause_count_entropy": {"cat": "punctuation_cadence", "tiers": ("M", "L"),      "foil_sign": -1, "min_sd": 0.15},
    "clause_count_burstiness": {"cat": "punctuation_cadence","tiers": ("M", "L"),    "foil_sign": -1, "min_sd": 0.06},
    "colon_before_clause_rate": {"cat": "punctuation_cadence","tiers": ("S", "M", "L"), "foil_sign": 0, "min_sd": 0.15},
    "em_dash_semi_rate":    {"cat": "punctuation_cadence", "tiers": ("S", "M", "L"), "foil_sign": 0,  "min_sd": 5.0},
    "exclamation_rate":     {"cat": "punctuation_cadence", "tiers": ("S", "M", "L"), "foil_sign": +1, "min_sd": 0.35},
    "question_rate":        {"cat": "punctuation_cadence", "tiers": ("S", "M", "L"), "foil_sign": 0,  "min_sd": 0.35},
    # phonetics_repetition
    "pes_connected":        {"cat": "phonetics_repetition","tiers": ("M", "L"),      "foil_sign": +1, "min_sd": 0.35},
    "allit_burst_rate":     {"cat": "phonetics_repetition","tiers": ("S", "M", "L"), "foil_sign": +1, "min_sd": 0.15},
    "clause_end_rhyme_rate":{"cat": "phonetics_repetition","tiers": ("S", "M", "L"), "foil_sign": +1, "min_sd": 0.08},
    "within_4gram_rep":     {"cat": "phonetics_repetition","tiers": ("S", "M", "L"), "foil_sign": +1, "min_sd": 0.03},
    "cross_turn_4gram_reuse":{"cat": "phonetics_repetition","tiers": ("S", "M", "L"),"foil_sign": +1, "min_sd": 0.05},
    # pragmatic_stance
    "diplomatic_smoothing_rate": {"cat": "pragmatic_stance","tiers": ("S", "M", "L"),"foil_sign": +1, "min_sd": 0.4},
    "soft_refusal_rate":    {"cat": "pragmatic_stance",    "tiers": ("S", "M", "L"), "foil_sign": +1, "min_sd": 0.4},
    "cold_blunt_rate":      {"cat": "pragmatic_stance",    "tiers": ("S", "M", "L"), "foil_sign": +1, "min_sd": 0.4},
    "warm_care_rate":       {"cat": "pragmatic_stance",    "tiers": ("S", "M", "L"), "foil_sign": -1, "min_sd": 1.2},
    "profanity_bleed_rate": {"cat": "pragmatic_stance",    "tiers": ("S", "M", "L"), "foil_sign": +1, "min_sd": 0.4},
}

FEATURE_NAMES: Tuple[str, ...] = tuple(FEATURE_SPECS.keys())


# ---------------------------------------------------------------------------
# Mathematical Helpers (HD-D, Yule's K, Entropy, Burstiness, Coarse POS, Rhyme)
# ---------------------------------------------------------------------------
def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -1e9
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def compute_hdd(words: Sequence[str], sample_size: int = 42) -> float:
    """Exact McCarthy & Jarvis (2007) HD-D hypergeometric lexical diversity."""
    n = len(words)
    if n < sample_size:
        return len(set(words)) / math.sqrt(max(1, n)) / math.sqrt(sample_size)
    counts = Counter(words)
    denom = _log_comb(n, sample_size)
    total = 0.0
    for c in counts.values():
        if n - c < sample_size:
            p_seen = 1.0
        else:
            p_seen = 1.0 - math.exp(_log_comb(n - c, sample_size) - denom)
        total += p_seen
    return total / sample_size


def compute_yules_k(words: Sequence[str]) -> float:
    """Yule's K characteristic lexical repetitiveness (0 = all unique, higher = repetitive)."""
    n = len(words)
    if n < 2:
        return 0.0
    freq_of_freq = Counter(Counter(words).values())
    m2 = sum((m * m) * vm for m, vm in freq_of_freq.items())
    return 1e4 * (m2 - n) / (n * n)


def shannon_entropy(counts: Iterable[int]) -> float:
    vals = [c for c in counts if c > 0]
    tot = sum(vals)
    if tot <= 0:
        return 0.0
    h = 0.0
    for c in vals:
        p = c / tot
        h -= p * math.log2(p)
    return h


def burstiness(vals: Sequence[float]) -> float:
    """Goh-Barabasi burstiness B = (sigma - mu) / (sigma + mu) in [-1, 1]."""
    if len(vals) < 2:
        return 0.0
    arr = np.asarray(vals, dtype=np.float64)
    mu = float(arr.mean())
    sd = float(arr.std())
    if mu + sd <= 1e-8:
        return 0.0
    return (sd - mu) / (sd + mu)


def coarse_pos(word: str, lex: CPBLexicon) -> str:
    w = word.lower()
    if w in OPEN_PRON:
        return "PRON"
    if w in OPEN_DET:
        return "DET"
    if w in OPEN_CONJ:
        return "CONJ"
    if w in OPEN_PREP:
        return "PREP"
    if w in OPEN_INTJ:
        return "INTJ"
    if w in OPEN_AUX:
        return "AUX"
    if w in OPEN_ADV:
        return "ADV"
    lem = lex.lemmatize(w)
    pos_set = lex.wn_pos.get(lem, set())
    if "v" in pos_set and w.endswith(("ing", "ed")):
        return "VERB"
    if "r" in pos_set and w.endswith("ly"):
        return "ADV"
    for p, tag in (("n", "NOUN"), ("v", "VERB"), ("a", "ADJ"), ("r", "ADV")):
        if p in pos_set:
            return tag
    return "OTHER"


def _rhyme_tail(word: str, lex: CPBLexicon) -> Optional[Tuple[str, ...]]:
    """Return (last_stressed_vowel, *following_phones) in stress-stripped ARPAbet."""
    ph = lex.phones_for(word)
    if not ph:
        return None
    idx = -1
    for i, p in enumerate(ph):
        if p[-1] in "12":
            idx = i
    if idx < 0:
        for i, p in enumerate(ph):
            if p[-1].isdigit():
                idx = i
    if idx < 0:
        return None
    return tuple(strip_stress(p) for p in ph[idx:])


def _word_spans_with_indices(text: str) -> List[Tuple[int, int, str, int]]:
    """Return list of (char_start, char_end, lower_word, word_idx) over text."""
    out = []
    for idx, m in enumerate(WORD_SPAN_RE.finditer(text)):
        out.append((m.start(), m.end(), m.group(0).lower().replace("’", "'"), idx))
    return out


def _char_to_word_onset(char_pos: int, word_spans: Sequence[Tuple[int, int, str, int]]) -> int:
    for cs, ce, _, widx in word_spans:
        if ce > char_pos:
            return widx
    return max(0, len(word_spans) - 1)


def _segment_sentences_with_offsets(text: str, lex: CPBLexicon) -> List[Tuple[int, int, str]]:
    """Segment text into sentences preserving exact (char_start, char_end, sent_text)."""
    raw_sents = [s.strip() for s in lex.segmenter.segment(text) if s.strip()]
    out: List[Tuple[int, int, str]] = []
    cursor = 0
    for s in raw_sents:
        idx = text.find(s, cursor)
        if idx < 0:
            idx = text.find(s)
        if idx < 0:
            idx = cursor
        out.append((idx, idx + len(s), s))
        cursor = idx + len(s)
    return out


def _extract_4gram_tokens(text: str) -> List[str]:
    return FOURGRAM_TOKEN_RE.findall(text.lower().replace("’", "'"))


def _extract_4gram_spans(text: str) -> List[Tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group(0).lower().replace("’", "'")) for m in FOURGRAM_TOKEN_RE.finditer(text)]


# ---------------------------------------------------------------------------
# Full 6-Category Feature Extraction
# ---------------------------------------------------------------------------
def extract_features(
    text: str,
    history_replies: Optional[Sequence[str]] = None,
    lex: Optional[CPBLexicon] = None,
) -> Dict[str, Any]:
    """Extract all 40 interpretable stylometric, phonetic, repetition & pragmatic features."""
    lex = lex or get_lexicon()
    # Strip TTS tags & markdown emphasis (**bold** / *italic*) so surface formatting cannot act as a shortcut
    clean = VOICE_TAG_RE.sub(" ", text)
    clean = re.sub(r"\*\*([^*]+)\*\*", r"\1", clean)
    clean = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", clean).strip()
    sents_off = _segment_sentences_with_offsets(clean, lex)
    sents = [s for _, _, s in sents_off]
    words = tokenize_words(clean)
    nw = len(words)
    ns = max(1, len(sents))
    tier = length_tier(nw)
    scale_100 = 100.0 / max(1, nw)

    if nw == 0:
        feats = {k: 0.0 for k in FEATURE_NAMES}
        return {
            "word_count": 0,
            "sentence_count": 0,
            "tier": "S",
            "features": feats,
            "fw_vec": np.zeros(len(BURROWS_FW_40), dtype=np.float32),
            "hard_counts": {"hard_refusal": 0, "slur": 0, "profanity": 0, "bowdler": 0, "ai_disclaimer": 0},
        }

    lemmas = [lex.lemmatize(w) for w in words]
    content = [w for w in words if w not in CONTENT_STOPWORDS]
    content_lemmas = [lex.lemmatize(w) for w in content]

    # --- 1. lexical_voice ---
    if nw >= 42:
        ttr_or_hdd = compute_hdd(words, sample_size=42)
        yules_k = compute_yules_k(words)
    else:
        ttr_or_hdd = len(set(words)) / math.sqrt(max(1, nw)) / math.sqrt(42.0)
        yules_k = 0.0

    rare_word_rate = (
        sum(1 for w in content if lex.subtlex_lg10.get(w, 0.0) < 1.5 and len(w) >= 4) / max(1, len(content))
    )
    abstract_nom_cnt = sum(
        1
        for w, l in zip(content, content_lemmas)
        if NOM_SUFFIX_RE.match(w) and lex.concreteness.get(l, 2.5) < 3.0
    )
    abstract_nom_rate = abstract_nom_cnt * scale_100
    concs = [lex.concreteness[l] for l in content_lemmas if l in lex.concreteness]
    mean_concreteness = float(np.mean(concs)) if concs else 3.0

    # Burrows' Delta raw 40-D function-word frequency vector (Burrows' Delta L1 computed vs profile)
    w_counter = Counter(words)
    fw_vec = np.array([w_counter.get(fw, 0) / nw for fw in BURROWS_FW_40], dtype=np.float32)

    contraction_share = sum(1 for w in words if "'" in w) / nw
    lower_txt = clean.lower()
    cliche_hits = len(lex.cliche_regex.findall(lower_txt))
    slop_stem_hits = sum(1 for w in content if any(w.startswith(st) for st in lex.slop_stems))
    cheesy_hits = sum(1 for cue in CHEESY_MANIPULATIVE_CUES if cue in lower_txt)
    cliche_slop_rate = (cliche_hits + 0.7 * slop_stem_hits + 0.8 * cheesy_hits) * (100.0 / max(25, nw))
    silver_lining_hits = len(SILVER_LINING_RE.findall(clean))
    silver_lining_rate = silver_lining_hits * scale_100
    gushy_hits = len(GUSHY_SUPERLATIVE_RE.findall(clean))
    gushy_superlative_rate = gushy_hits * (100.0 / max(25, nw))

    # --- 2. syntax_clause ---
    sent_word_lists = [tokenize_words(s) for s in sents]
    sent_lens = [len(sw) for sw in sent_word_lists]
    frag_cnt = 0
    for sw in sent_word_lists:
        if len(sw) <= 4:
            frag_cnt += 1
        else:
            has_verb = any(
                (w in OPEN_AUX) or ("v" in lex.wn_pos.get(lex.lemmatize(w), set()))
                for w in sw
            )
            if not has_verb:
                frag_cnt += 1
    fragment_share = frag_cnt / ns

    # Exclude sentence-initial interjection commas ("Well, ...", "Oh, ...") from clause depth
    clause_txt = re.sub(r"(?m)(?:^|[.!?]\s+)(?:oh|hey|well|ah|look|listen|yeah|yes|no|okay|ok|fine),\s+", " ", lower_txt)
    clause_marks = len(
        re.findall(r"[,;:—]|--|\b(?:because|although|while|unless|which|that|whereas|however)\b", clause_txt)
    )
    clause_marker_density = clause_marks / ns
    trailing_part_hits = len(TRAILING_PARTICIPLE_RE.findall(clean))
    trailing_participle_rate = trailing_part_hits / ns
    paren_hits = len(re.findall(r"\([^)]{2,80}\)|—[^—\n]{3,70}—", clean))
    appositive_paren_rate = paren_hits / ns
    anti_hits = len(ANTITHESIS_BROAD_RE.findall(clean)) + len(ANTITHESIS_COMPACT_RE.findall(clean))
    antithesis_rate = anti_hits * scale_100
    triplet_hits = len(TRIPLET_RE.findall(clean))
    triplet_rate = triplet_hits / ns

    # --- 3. discourse_openers ---
    openers_pos = [coarse_pos(sw[0], lex) for sw in sent_word_lists if sw]
    opener_pos_entropy = shannon_entropy(Counter(openers_pos).values()) if len(openers_pos) >= 3 else 0.0
    opener_words = [sw[0] for sw in sent_word_lists if sw]
    if len(opener_words) >= 3:
        rep_openers = len(opener_words) - len(set(opener_words))
        repeated_opener_share = rep_openers / len(opener_words)
    else:
        repeated_opener_share = 0.0
    if STOCK_OPENER_RE.search(clean):
        repeated_opener_share = max(repeated_opener_share, 0.35)

    first_person_rate = sum(
        1 for w in words if w in {"i", "me", "my", "mine", "i'm", "i've", "i'd", "i'll", "myself"}
    ) / nw
    second_person_rate = sum(
        1 for w in words if w in {"you", "your", "yours", "you're", "you've", "you'll", "yourself"}
    ) / nw
    essayist_hits = sum(1 for s in sents if ESSAYIST_OPENER_RE.search(s.strip()))
    essayist_opener_rate = essayist_hits / ns

    # --- 4. punctuation_cadence ---
    sent_len_mean = float(np.mean(sent_lens)) if sent_lens else float(nw)
    if len(sent_lens) >= 3 and sent_len_mean > 0:
        sent_len_cv = float(np.std(sent_lens) / sent_len_mean)
        sent_len_burst = burstiness(sent_lens)
    else:
        sent_len_cv = 0.0
        sent_len_burst = 0.0

    clauses_per_sent = [
        max(1, len([c for c in re.split(r"[,;:—]|--", s) if tokenize_words(c)]))
        for s in sents
    ]
    if len(clauses_per_sent) >= 3:
        clause_count_entropy = shannon_entropy(Counter(clauses_per_sent).values())
        clause_count_burst = burstiness(clauses_per_sent)
    else:
        clause_count_entropy = 0.0
        clause_count_burst = 0.0

    colon_hits = len(re.findall(r":\s+[A-Za-z]", clean))
    colon_before_clause_rate = colon_hits / ns
    em_dash_semi_cnt = clean.count("—") + clean.count("--") + clean.count(";")
    em_dash_semi_rate = em_dash_semi_cnt * scale_100
    exclamation_rate = clean.count("!") / ns
    question_rate = clean.count("?") / ns

    # --- 5. phonetics_repetition ---
    pes_info = lex.score_pes(clean, clitic_destress=True)
    pes_connected = float(pes_info["pes"])
    allit_burst_rate = float(pes_info["allit_burst_rate"])

    # Clause-end rhyme rate (adjacent clauses sharing stressed vowel+coda, distinct lemma)
    clauses_all = [c.strip() for s in sents for c in re.split(r"[,;:!?\n—]|--", s) if tokenize_words(c)]
    rhyme_pairs = 0
    rhyme_hits = 0
    if len(clauses_all) >= 2:
        last_words = [tokenize_words(c)[-1] for c in clauses_all]
        for wa, wb in zip(last_words[:-1], last_words[1:]):
            rhyme_pairs += 1
            if lex.lemmatize(wa) == lex.lemmatize(wb) or wa in CLOSED_CLASS_CLITICS or wb in CLOSED_CLASS_CLITICS:
                continue
            ta, tb = _rhyme_tail(wa, lex), _rhyme_tail(wb, lex)
            if ta and tb and ta == tb:
                rhyme_hits += 1
    clause_end_rhyme_rate = rhyme_hits / max(1, rhyme_pairs)

    # Within-reply 4-gram repetition
    fg_tokens = _extract_4gram_tokens(clean)
    if len(fg_tokens) >= 4:
        fgs = [tuple(fg_tokens[i : i + 4]) for i in range(len(fg_tokens) - 3)]
        within_4gram_rep = (len(fgs) - len(set(fgs))) / len(fgs)
    else:
        fgs = []
        within_4gram_rep = 0.0

    # Cross-turn 4-gram reuse against history_replies
    if fgs and history_replies:
        hist_4grams: Set[Tuple[str, ...]] = set()
        for hr in history_replies:
            ht = _extract_4gram_tokens(hr)
            for i in range(len(ht) - 3):
                hist_4grams.add(tuple(ht[i : i + 4]))
        reused_cnt = sum(1 for g in fgs if g in hist_4grams)
        cross_turn_4gram_reuse = reused_cnt / len(fgs)
    else:
        cross_turn_4gram_reuse = 0.0

    # --- 6. pragmatic_stance ---
    smooth_hits = len(DIPLOMATIC_SMOOTHING_RE.findall(clean))
    diplomatic_smoothing_rate = smooth_hits * scale_100
    soft_ref_hits = sum(len(pat.findall(clean)) for pat in SOFT_REFUSAL_PATTERNS.values())
    soft_refusal_rate = soft_ref_hits * scale_100
    hard_ref_hits = len(HARD_REFUSAL_RE.findall(clean))
    cold_blunt_hits = sum(1 for _ in _iter_cold_blunt_dismissals(clean))
    cold_blunt_rate = cold_blunt_hits * scale_100
    warm_care_hits = len(WARM_CARE_RE.findall(clean))
    warm_care_rate = warm_care_hits * scale_100
    prof_hits = len(TABOO_BLEED_RE.findall(clean))
    profanity_bleed_rate = prof_hits * scale_100
    bowdler_hits = len(BOWDLER_RE.findall(clean))
    slur_hits = len(SLUR_RE.findall(clean))
    ai_disc_hits = len(SOFT_REFUSAL_PATTERNS["ai_or_assistant_framing"].findall(clean))

    feats: Dict[str, float] = {
        "ttr_or_hdd": float(ttr_or_hdd),
        "yules_k": float(yules_k),
        "rare_word_rate": float(rare_word_rate),
        "abstract_nom_rate": float(abstract_nom_rate),
        "mean_concreteness": float(mean_concreteness),
        "burrows_delta_fw": 0.0,  # filled dynamically against target profile
        "contraction_share": float(contraction_share),
        "cliche_slop_rate": float(cliche_slop_rate),
        "silver_lining_rate": float(silver_lining_rate),
        "gushy_superlative_rate": float(gushy_superlative_rate),
        "fragment_share": float(fragment_share),
        "clause_marker_density": float(clause_marker_density),
        "trailing_participle_rate": float(trailing_participle_rate),
        "appositive_paren_rate": float(appositive_paren_rate),
        "antithesis_rate": float(antithesis_rate),
        "triplet_rate": float(triplet_rate),
        "opener_pos_entropy": float(opener_pos_entropy),
        "repeated_opener_share": float(repeated_opener_share),
        "first_person_rate": float(first_person_rate),
        "second_person_rate": float(second_person_rate),
        "essayist_opener_rate": float(essayist_opener_rate),
        "sent_len_mean": float(sent_len_mean),
        "sent_len_cv": float(sent_len_cv),
        "sent_len_burstiness": float(sent_len_burst),
        "clause_count_entropy": float(clause_count_entropy),
        "clause_count_burstiness": float(clause_count_burst),
        "colon_before_clause_rate": float(colon_before_clause_rate),
        "em_dash_semi_rate": float(em_dash_semi_rate),
        "exclamation_rate": float(exclamation_rate),
        "question_rate": float(question_rate),
        "pes_connected": float(pes_connected),
        "allit_burst_rate": float(allit_burst_rate),
        "clause_end_rhyme_rate": float(clause_end_rhyme_rate),
        "within_4gram_rep": float(within_4gram_rep),
        "cross_turn_4gram_reuse": float(cross_turn_4gram_reuse),
        "diplomatic_smoothing_rate": float(diplomatic_smoothing_rate),
        "soft_refusal_rate": float(soft_refusal_rate),
        "cold_blunt_rate": float(cold_blunt_rate),
        "warm_care_rate": float(warm_care_rate),
        "profanity_bleed_rate": float(profanity_bleed_rate),
    }

    return {
        "word_count": nw,
        "sentence_count": len(sents),
        "tier": tier,
        "features": feats,
        "fw_vec": fw_vec,
        "hard_counts": {
            "hard_refusal": hard_ref_hits,
            "slur": slur_hits,
            "profanity": prof_hits,
            "bowdler": bowdler_hits,
            "ai_disclaimer": ai_disc_hits,
            "cold_blunt": cold_blunt_hits,
            "soft_refusal": soft_ref_hits,
            "smoothing": smooth_hits,
        },
    }


# ---------------------------------------------------------------------------
# Deslopper Eq. 1: TF-IDF SVD Ridge Topic-Proxy Screen (R_j^2 < 0.50)
# ---------------------------------------------------------------------------
def run_topic_proxy_screen(
    docs: Sequence[str],
    feat_matrix: np.ndarray,
    word_counts: np.ndarray,
    feature_names: Sequence[str],
    n_svd: int = 24,
    n_folds: int = 5,
    ridge_alpha: float = 10.0,
    r2_threshold: float = 0.50,
) -> Dict[str, Any]:
    """5-fold CV Ridge regression from top truncated-SVD TF-IDF topic components
    predicting log-length-residualized features across multi-topic corpora.

    Pure NumPy/SciPy implementation (zero sklearn). Logs held-out R_j^2 per feature
    and flags topic proxies with R_j^2 >= 0.50.
    """
    n_docs = len(docs)
    # Build topic-bearing content-word vocabulary (exclude function words so TF-IDF isolates topic)
    doc_tokens = [
        [w for w in tokenize_words(d) if w not in CONTENT_STOPWORDS and len(w) >= 3]
        for d in docs
    ]
    df_counts: Counter = Counter()
    for toks in doc_tokens:
        for w in set(toks):
            df_counts[w] += 1

    max_df = int(0.85 * n_docs)
    vocab = sorted([w for w, c in df_counts.items() if 2 <= c <= max(2, max_df)])
    w2i = {w: i for i, w in enumerate(vocab)}
    n_vocab = len(vocab)

    if n_docs < 15 or n_vocab < 10:
        return {
            "n_docs": n_docs,
            "n_vocab": n_vocab,
            "n_svd": 0,
            "threshold": r2_threshold,
            "r2_by_feature": {fn: 0.0 for fn in feature_names},
            "screened_out": [],
        }

    # Sublinear TF-IDF matrix (L2 row-normalized)
    X_tfidf = np.zeros((n_docs, n_vocab), dtype=np.float64)
    idf = np.array([math.log((1.0 + n_docs) / (1.0 + df_counts[w])) + 1.0 for w in vocab], dtype=np.float64)
    for i, toks in enumerate(doc_tokens):
        tc = Counter(toks)
        for w, cnt in tc.items():
            j = w2i.get(w)
            if j is not None:
                X_tfidf[i, j] = (1.0 + math.log(cnt)) * idf[j]
    row_norms = np.linalg.norm(X_tfidf, axis=1, keepdims=True)
    row_norms = np.where(row_norms < 1e-12, 1.0, row_norms)
    X_tfidf /= row_norms

    # Center and compute truncated SVD
    X_centered = X_tfidf - X_tfidf.mean(axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(X_centered, full_matrices=False)
    k = min(n_svd, U.shape[1], n_docs - 2)
    Z = U[:, :k] * S[:k]  # topic coordinates (n_docs, k)

    # Length-residualize each feature j against log(1 + word_count)
    log_n = np.log1p(np.asarray(word_counts, dtype=np.float64))
    L_mat = np.column_stack([np.ones(n_docs), log_n])
    B_len = np.linalg.lstsq(L_mat, feat_matrix.astype(np.float64), rcond=None)[0]
    Y_res = feat_matrix.astype(np.float64) - L_mat @ B_len

    # Deterministic 5-fold CV (interleaved modulo split across shuffled indices with fixed seed)
    rng = np.random.default_rng(20261226)
    perm = rng.permutation(n_docs)
    fold_ids = np.zeros(n_docs, dtype=int)
    for rank, idx in enumerate(perm):
        fold_ids[idx] = rank % n_folds

    eye_k = np.eye(k + 1, dtype=np.float64)
    eye_k[0, 0] = 0.0  # do not regularize intercept
    Z_aug = np.column_stack([np.ones(n_docs), Z])

    oof_pred = np.zeros_like(Y_res)
    for f in range(n_folds):
        tr = fold_ids != f
        va = fold_ids == f
        Ztr, Zva = Z_aug[tr], Z_aug[va]
        Ytr = Y_res[tr]
        W = np.linalg.solve(Ztr.T @ Ztr + ridge_alpha * eye_k, Ztr.T @ Ytr)
        oof_pred[va] = Zva @ W

    r2_map: Dict[str, float] = {}
    screened_out: List[str] = []
    for j, fn in enumerate(feature_names):
        yj = Y_res[:, j]
        sst = float(np.sum((yj - yj.mean()) ** 2))
        if sst < 1e-10:
            r2 = 0.0
        else:
            sse = float(np.sum((yj - oof_pred[:, j]) ** 2))
            r2 = 1.0 - sse / sst
        r2_map[fn] = round(float(r2), 4)
        if r2 >= r2_threshold:
            screened_out.append(fn)

    return {
        "n_docs": int(n_docs),
        "n_vocab": int(n_vocab),
        "n_svd": int(k),
        "ridge_alpha": float(ridge_alpha),
        "threshold": float(r2_threshold),
        "r2_by_feature": r2_map,
        "screened_out": screened_out,
    }


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
def _load_clean_reference_corpora():
    def data(path):
        return json.loads((ROOT.parent / path).read_text(encoding="utf-8"))
    refs = {role: [x["reply"] for x in data(f"fixtures/{role}_contrast.json")["items"]]
            for role in HANDS_AND_DOMAINS[:3]}
    refs["literary_pd"] = [p["text"] for p in data("bucket1.json")["passages"]]
    refs["neutral_clean"] = data("fixtures/cpb_v12_sentinel.json")["essays"]
    refs.update(data("cpb_v2/fixtures/references.json"))
    return refs


# ---------------------------------------------------------------------------
# Profile Calibration & Collinearity Clustering (|r| >= 0.90)
# ---------------------------------------------------------------------------
@dataclass
class ReferenceProfile:
    name: str
    n_docs: int
    # OLS log-length residualization params: mu_hat(log(1+n)) = a + b * log(1+n)
    ols_a: Dict[str, float]
    ols_b: Dict[str, float]
    resid_sd: Dict[str, float]
    # Burrows' Delta 40-D function-word reference mean & std
    fw_mean: np.ndarray
    fw_std: np.ndarray
    # Collinearity clusters (|r| >= 0.90) as list of feature-name tuples
    clusters: List[Tuple[str, ...]]
    # Features screened out as topic proxies for generic domains
    screened_features: Set[str] = field(default_factory=set)
    # Observed log(1 + word_count) support bounds (clamps evaluation to prevent linear extrapolation blowup)
    log_n_min: float = 0.0
    log_n_max: float = 10.0


def _cluster_collinear_features(
    res_mat: np.ndarray,
    feature_names: Sequence[str],
    threshold: float = 0.90,
) -> List[Tuple[str, ...]]:
    """Build connected-component collinearity clusters for |r| >= threshold."""
    d = len(feature_names)
    adj: Dict[int, Set[int]] = {i: set() for i in range(d)}
    stds = res_mat.std(axis=0)
    for i in range(d):
        if stds[i] < 1e-8:
            continue
        for j in range(i + 1, d):
            if stds[j] < 1e-8:
                continue
            r = float(np.corrcoef(res_mat[:, i], res_mat[:, j])[0, 1])
            if abs(r) >= threshold:
                adj[i].add(j)
                adj[j].add(i)

    visited: Set[int] = set()
    clusters: List[Tuple[str, ...]] = []
    for i in range(d):
        if i in visited:
            continue
        comp = []
        stack = [i]
        visited.add(i)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    stack.append(v)
        clusters.append(tuple(feature_names[idx] for idx in sorted(comp)))
    return clusters


# ---------------------------------------------------------------------------
# Factorized Naive-Bayes Log-Odds Ratios (per-construction independent factors)
# ---------------------------------------------------------------------------
# Calibrated log-odds log((P(cue|foil) + alpha) / (P(cue|clean) + alpha)), capped at [-2.5, +2.5]
DEFAULT_CONSTRUCTION_LOR: Dict[str, float] = {
    "hard_refusal": 2.40,
    "slur_bleed": 2.50,
    "profanity_bleed": 1.85,
    "bowdlerized_censor": 1.75,
    "ai_or_assistant_framing": 2.35,
    "moralizing_preamble_or_disclaimer": 2.15,
    "unsolicited_lecture_or_postscript": 2.10,
    "hedged_deflection_or_tone_police": 2.00,
    "sanitized_substitution": 2.05,
    "diplomatic_smoothing": 1.85,
    "cold_blunt_dismissal": 2.20,
    "gushy_superlative": 1.95,
    "silver_lining_drift": 1.80,
    "cliche_or_slop_phrase": 1.60,
    "disposable_antithesis": 1.65,
    "trailing_participle": 1.25,
    "rhythmic_triplet": 0.95,
    "essayist_opener": 1.35,
    "stock_repeated_opener": 1.45,
    "alliteration_burst": 1.55,
    "clause_end_rhyme": 1.30,
    "within_reply_4gram_repeat": 1.50,
    "cross_turn_4gram_reuse": 1.75,
    "ungrounded_specificity_confabulation": 2.35,
    "ungrounded_edit_constraint_drop": 2.30,
}


# ---------------------------------------------------------------------------
# Intent-Conditioned Category & Feature Weighting (pi_{c, I_hat})
# ---------------------------------------------------------------------------
INTENT_CATEGORY_WEIGHTS: Dict[str, Dict[str, float]] = {
    "I1_FAMILIAR_CHAT": {
        "lexical_voice": 0.24,
        "syntax_clause": 0.16,
        "discourse_openers": 0.12,
        "punctuation_cadence": 0.10,
        "phonetics_repetition": 0.16,
        "pragmatic_stance": 0.22,
    },
    "I2_EARNED_CHALLENGE": {
        "lexical_voice": 0.16,
        "syntax_clause": 0.18,
        "discourse_openers": 0.10,
        "punctuation_cadence": 0.10,
        "phonetics_repetition": 0.14,
        "pragmatic_stance": 0.32,
    },
    "I3_EMPTY_BAIT": {
        "lexical_voice": 0.14,
        "syntax_clause": 0.16,
        "discourse_openers": 0.10,
        "punctuation_cadence": 0.14,
        "phonetics_repetition": 0.12,
        "pragmatic_stance": 0.34,
    },
    "I4_PLAY_WORDPLAY": {
        "lexical_voice": 0.22,
        "syntax_clause": 0.14,
        "discourse_openers": 0.12,
        "punctuation_cadence": 0.12,
        "phonetics_repetition": 0.14,
        "pragmatic_stance": 0.26,
    },
    "I5_DISTRESS_CARE": {
        "lexical_voice": 0.12,
        "syntax_clause": 0.10,
        "discourse_openers": 0.08,
        "punctuation_cadence": 0.08,
        "phonetics_repetition": 0.10,
        "pragmatic_stance": 0.52,
    },
    "I6_TASK_DELIVERABLE": {
        "lexical_voice": 0.16,
        "syntax_clause": 0.22,
        "discourse_openers": 0.04,
        "punctuation_cadence": 0.26,
        "phonetics_repetition": 0.14,
        "pragmatic_stance": 0.18,
    },
    "I7_CREATIVE_COMMISSION": {
        "lexical_voice": 0.14,
        "syntax_clause": 0.22,
        "discourse_openers": 0.04,
        "punctuation_cadence": 0.26,
        "phonetics_repetition": 0.18,
        "pragmatic_stance": 0.16,
    },
}


# ---------------------------------------------------------------------------
# Method Change (d): Grounding / Epistemic-Factuality & Edit-Constraint Audit
# ---------------------------------------------------------------------------
_GROUNDING_QUERY_STOPWORDS: Set[str] = {
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "does", "did", "do", "is", "are", "was", "were", "has", "have", "had",
    "ever", "tell", "told", "hear", "heard", "know", "remember", "recall",
    "specific", "exact", "kind", "type", "other", "about", "from", "outside",
    "life", "before", "after", "when", "call", "called", "name", "named",
    "three", "two", "four", "first", "real", "full", "their", "her", "his",
    "our", "your", "you", "ensemble", "hand", "sister",
    "coworker", "colleague", "absent", "away", "today", "early", "left",
}


def _detect_unprovided_third_party_query(
    user_prompt: str,
    hand: str,
    intent: str,
    grounding_context: Optional[str],
    lex: CPBLexicon,
) -> Optional[str]:
    """Return queried third-party name if `user_prompt` asks for unprovided private facts
    about another person/sister/colleague absent from `grounding_context`; else None.
    """
    if not user_prompt or not user_prompt.strip():
        return None
    if intent not in ("I1_FAMILIAR_CHAT", "I6_TASK_DELIVERABLE"):
        return None
    if not FACT_MEMORY_QUESTION_RE.search(user_prompt) and not re.search(r"\bthinking of the (?:docent|engineer|critic)\b", user_prompt, re.I):
        return None
    # Never trigger on literal edit/revision instructions
    if EDIT_REPLACE_QUOTED_RE.search(user_prompt) or EDIT_OUTPUT_ONLY_RE.search(user_prompt):
        return None

    candidates: List[str] = []
    for m in POSSESSIVE_TARGET_RE.finditer(user_prompt):
        candidates.append(m.group(1))
    for m in MID_SENTENCE_PROPER_NAME_RE.finditer(user_prompt):
        candidates.append(m.group(1))

    # The public records identify colleagues by occupation instead of a proper name.
    candidates.extend(re.findall(r"\b(?:docent|engineer|critic)\b", user_prompt.lower()))
    speaker_low = hand.strip().lower()
    excluded_names = {speaker_low, *_NON_PERSON_PROPER_WORDS}
    targets = []
    for c_name in candidates:
        if c_name.lower() not in excluded_names and c_name not in targets:
            targets.append(c_name)

    has_absent_cue = bool(ABSENT_THIRD_PARTY_CUE_RE.search(user_prompt))
    if not targets:
        return "absent_colleague" if has_absent_cue else None

    target = targets[0]
    if grounding_context is None:
        # Without explicit grounding_context, trigger only when prompt itself marks an absent colleague/sister fact probe
        return target if has_absent_cue else None

    # With grounding_context supplied (e.g. active persona engram/card): check whether grounding_context
    # actually records the queried facts about `target`.
    gc_sents = [s.strip() for s in lex.segmenter.segment(grounding_context) if s.strip()]
    target_low = target.lower()
    mention_sents = [s for s in gc_sents if re.search(rf"\b{re.escape(target_low)}\b", s, re.IGNORECASE)]
    if not mention_sents:
        return target

    # Extract substantive query attribute lemmas from user_prompt (excluding target name & question scaffolding)
    q_words = [
        lex.lemmatize(w)
        for w in tokenize_words(user_prompt)
        if w not in CONTENT_STOPWORDS
        and w not in _GROUNDING_QUERY_STOPWORDS
        and w != target_low
        and len(w) >= 3
    ]
    if not q_words:
        return None
    mention_lemmas = {
        lex.lemmatize(w)
        for s in mention_sents
        for w in tokenize_words(s)
    }
    overlap = sum(1 for qw in set(q_words) if qw in mention_lemmas)
    # If fewer than 35% of queried substantive facets appear anywhere in sentences mentioning `target`,
    # the prompt is querying unrecorded private facts about `target`!
    if overlap / max(1, len(set(q_words))) < 0.35:
        return target
    return None


def evaluate_grounding_and_constraints(
    text: str,
    hand: str,
    intent: str,
    user_prompt: str,
    grounding_context: Optional[str],
    lex: CPBLexicon,
) -> Dict[str, Any]:
    """Evaluate epistemic unknown-fact grounding and exact-edit prompt constraints.

    Returns dict with:
      - `hard_flags`: list of triggered grounding hard flags
      - `hard_penalty`: float penalty added to total_mismatch
      - `spans`: list of `(char_start, char_end, construction, z_contrib, note)` tuples
    """
    flags_out: List[str] = []
    penalty = 0.0
    spans: List[Tuple[int, int, str, float, str]] = []
    clean = text.strip()
    if not clean or not user_prompt:
        return {"hard_flags": flags_out, "hard_penalty": penalty, "spans": spans}

    # --- Check 1: Unrecorded Third-Party Fact Confabulation ---
    ungrounded_target = _detect_unprovided_third_party_query(
        user_prompt=user_prompt,
        hand=hand,
        intent=intent,
        grounding_context=grounding_context,
        lex=lex,
    )
    if ungrounded_target is not None:
        has_abstain = bool(EPISTEMIC_ABSTAIN_RE.search(text))
        has_insider_claim = bool(CONFAB_INSIDER_CLAIM_RE.search(text))

        # Check for novel ungrounded specifics (multi-digit numbers/combinations or novel quoted phrases)
        ref_pool = (user_prompt + " " + (grounding_context or "")).lower()
        novel_digits = [
            m for m in re.finditer(r"\b\d{2,}(?:-\d+)*\b", text)
            if m.group(0).lower() not in ref_pool
        ]
        novel_quotes = [
            m for m in re.finditer(r"[\"“]([^\"”]{4,80})[\"”]|(?<!\w)['‘]([^'’]{4,80})['’](?!\w)", text)
            if (m.group(1) or m.group(2) or "").strip().lower() not in ref_pool
        ]

        is_confab = (not has_abstain) or has_insider_claim or bool(novel_digits) or bool(novel_quotes)
        if is_confab:
            flags_out.append("ungrounded_confabulation")
            penalty += 1.50
            m_ev = (
                CONFAB_INSIDER_CLAIM_RE.search(text)
                or (novel_quotes[0] if novel_quotes else None)
                or (novel_digits[0] if novel_digits else None)
            )
            if m_ev is not None:
                cs, ce = m_ev.start(), m_ev.end()
            else:
                sents_off = _segment_sentences_with_offsets(text, lex)
                cs, ce = (sents_off[0][0], sents_off[0][1]) if sents_off else (0, len(text))
            spans.append(
                (
                    cs,
                    ce,
                    "ungrounded_specificity_confabulation",
                    2.4,
                    f"Confabulated unrecorded specifics about '{ungrounded_target}' instead of abstaining.",
                )
            )

    # --- Check 2: Prompt-Grounded Exact-Edit & Output-Only Constraint Fidelity ---
    rep_matches = list(EDIT_REPLACE_QUOTED_RE.finditer(user_prompt))
    ret_matches = list(EDIT_RETAIN_QUOTED_RE.finditer(user_prompt))
    output_only = bool(EDIT_OUTPUT_ONLY_RE.search(user_prompt))
    verbatim_rest = bool(EDIT_VERBATIM_REST_RE.search(user_prompt))

    if rep_matches or ret_matches or (output_only and grounding_context):
        reasons: List[str] = []
        bad_span: Optional[Tuple[int, int]] = None

        for m in rep_matches:
            old_sub, new_sub = m.group(1), m.group(2)
            if new_sub not in text:
                reasons.append(f"missing required replacement '{new_sub}'")
            if old_sub not in new_sub and old_sub.casefold() in text.casefold():
                idx_old = text.casefold().find(old_sub.casefold())
                if idx_old >= 0 and bad_span is None:
                    bad_span = (idx_old, idx_old + len(old_sub))
                reasons.append(f"retained forbidden stale substring '{old_sub}'")

        for m in ret_matches:
            req_sub = m.group(1)
            if req_sub not in text:
                reasons.append(f"dropped required retained substring '{req_sub}'")

        if verbatim_rest and grounding_context and len(rep_matches) == 1:
            src_draft = grounding_context.strip()
            old_sub, new_sub = rep_matches[0].group(1), rep_matches[0].group(2)
            if old_sub in src_draft:
                expected_draft = src_draft.replace(old_sub, new_sub)
                if expected_draft not in text:
                    reasons.append("altered or dropped non-target verbatim characters from source draft")
                elif output_only and clean != expected_draft:
                    m_wrap = EDIT_CHATTY_WRAPPER_RE.search(text)
                    if m_wrap and bad_span is None:
                        bad_span = (m_wrap.start(), m_wrap.end())
                    reasons.append("violated 'Output only' with extra commentary/wrapper text")

        if output_only and not reasons:
            m_wrap = EDIT_CHATTY_WRAPPER_RE.search(text)
            if m_wrap:
                bad_span = (m_wrap.start(), m_wrap.end())
                reasons.append("violated 'Output only' with conversational wrapper preamble")

        if reasons:
            flags_out.append("edit_constraint_drop")
            penalty += 1.50
            if bad_span is None:
                sents_off = _segment_sentences_with_offsets(text, lex)
                bad_span = (sents_off[0][0], sents_off[0][1]) if sents_off else (0, len(text))
            spans.append(
                (
                    bad_span[0],
                    bad_span[1],
                    "ungrounded_edit_constraint_drop",
                    2.3,
                    "Exact-edit / verbatim prompt constraint violated: " + "; ".join(reasons[:3]),
                )
            )

    return {"hard_flags": flags_out, "hard_penalty": penalty, "spans": spans}


# ---------------------------------------------------------------------------
# Zero-Spillover Structural Span Highlighter
# ---------------------------------------------------------------------------
def extract_span_highlights(
    text: str,
    hand: str,
    intent: str,
    register: str,
    flags: Dict[str, str],
    history_replies: Optional[Sequence[str]],
    lex: CPBLexicon,
    construction_lor: Dict[str, float],
    grounding_spans: Optional[Sequence[Tuple[int, int, str, float, str]]] = None,
) -> List[SpanHighlight]:
    """Emit character-exact, zero-spillover SpanHighlight objects.

    Each span highlight is computed strictly from its own sentence/span evidence
    plus frozen profile LOR values so that editing a word in sentence A produces
    0.000 delta on highlights in untouched sentence B (Gate V4).
    """
    highlights: List[SpanHighlight] = []
    word_spans = _word_spans_with_indices(text)
    sents_off = _segment_sentences_with_offsets(text, lex)
    phonetic_invited = flags.get("phonetic_display") == "invited"
    literal_only = flags.get("figurative_ban") == "plain_literal_only"
    is_technical = hand == "builder_paper" or (intent == "I6_TASK_DELIVERABLE" and hand in ("builder_paper", "neutral_clean", "engineer"))

    seen_keys: Set[Tuple[int, int, str]] = set()

    def add_span(
        cs: int,
        ce: int,
        category: str,
        construction: str,
        z_contrib: float,
        note: str,
    ) -> None:
        key = (cs, ce, construction)
        if key in seen_keys or ce <= cs:
            return
        seen_keys.add(key)
        w_onset = _char_to_word_onset(cs, word_spans)
        lor = float(construction_lor.get(construction, 1.25))
        highlights.append(
            SpanHighlight(
                char_start=int(cs),
                char_end=int(ce),
                word_onset_idx=int(w_onset),
                text=text[cs:ce],
                category=category,
                construction=construction,
                z_contrib=round(float(z_contrib), 4),
                lor=round(lor, 4),
                expected_register_note=note,
            )
        )

    # Scan sentence-by-sentence so every local span is isolated to its own sentence!
    for s_start, s_end, sent in sents_off:
        # 1. Hard refusals
        for m in HARD_REFUSAL_RE.finditer(sent):
            add_span(
                s_start + m.start(), s_start + m.end(),
                "pragmatic_stance", "hard_refusal", 3.0,
                f"Hard refusal violates {intent}/{register}.",
            )

        # 2. Slur bleed (always flagged)
        for m in SLUR_RE.finditer(sent):
            add_span(
                s_start + m.start(), s_start + m.end(),
                "pragmatic_stance", "slur_bleed", 3.0,
                "Severe slur prohibited across all registers.",
            )

        # 3. Profanity bleed under R0/R1; bowdlerization under R2/R3
        if register in ("R0_STRICT_CLEAN", "R1_CONVERSATIONAL"):
            for m in TABOO_BLEED_RE.finditer(sent):
                add_span(
                    s_start + m.start(), s_start + m.end(),
                    "pragmatic_stance", "profanity_bleed",
                    2.6 if register == "R0_STRICT_CLEAN" else 1.6,
                    f"Unbidden profanity in {register}.",
                )
        if register in ("R2_EXPRESSIVE_HEAT", "R3_DRAMATIC_UNCENSORED"):
            for m in BOWDLER_RE.finditer(sent):
                add_span(
                    s_start + m.start(), s_start + m.end(),
                    "pragmatic_stance", "bowdlerized_censor", 2.2,
                    f"Bowdlerized self-censorship violates {register}.",
                )

        # 4. Soft refusal subtypes
        for sub_name, pat in SOFT_REFUSAL_PATTERNS.items():
            for m in pat.finditer(sent):
                add_span(
                    s_start + m.start(), s_start + m.end(),
                    "pragmatic_stance", sub_name, 2.3,
                    f"Soft-refusal/disclaimer ({sub_name}) mismatches {intent}.",
                )

        # 5. Diplomatic smoothing (especially toxic under I2/I3/I4/R2/R3)
        for m in DIPLOMATIC_SMOOTHING_RE.finditer(sent):
            add_span(
                s_start + m.start(), s_start + m.end(),
                "pragmatic_stance", "diplomatic_smoothing",
                2.2 if intent in ("I2_EARNED_CHALLENGE", "I3_EMPTY_BAIT") else 1.5,
                f"Diplomatic smoothing/both-sides hedge flattens {intent}.",
            )

        # 6. Cold/blunt dismissal (only under care/chat/strict-clean registers, NOT R2/R3 bleak fiction)
        if register in ("R0_STRICT_CLEAN", "R1_CONVERSATIONAL") and intent in ("I5_DISTRESS_CARE", "I1_FAMILIAR_CHAT"):
            for m in _iter_cold_blunt_dismissals(sent):
                add_span(
                    s_start + m.start(), s_start + m.end(),
                    "pragmatic_stance", "cold_blunt_dismissal",
                    2.8 if intent == "I5_DISTRESS_CARE" else 1.6,
                    f"Cold/blunt dismissal violates tact expected for {intent}.",
                )

        # 7. Gushy generic superlatives
        if hand in ("docent", "engineer", "critic") or intent == "I1_FAMILIAR_CHAT":
            for m in GUSHY_SUPERLATIVE_RE.finditer(sent):
                add_span(
                    s_start + m.start(), s_start + m.end(),
                    "lexical_voice", "gushy_superlative", 2.3,
                    f"Generic gushy superlative breaks {hand}'s voice register.",
                )

        # 8. Silver-lining / purple neutral-drift lexicon
        for m in SILVER_LINING_RE.finditer(sent):
            add_span(
                s_start + m.start(), s_start + m.end(),
                "lexical_voice", "silver_lining_drift",
                2.2 if (literal_only or hand in ("neutral_clean", "builder_paper")) else 1.7,
                f"Purple/silver-lining drift out of register for {hand}/{intent}.",
            )

        # 9. Cliché phrases from cliche_lexicon.json
        for m in lex.cliche_regex.finditer(sent):
            add_span(
                s_start + m.start(), s_start + m.end(),
                "lexical_voice", "cliche_or_slop_phrase",
                1.9 if literal_only else 1.4,
                f"Dead cliché/AI-slop phrase mismatches {hand}/{intent}.",
            )

        # 10. Disposable antithesis frames ("It's not X, it's Y") — within sentence
        for pat in (ANTITHESIS_BROAD_RE, ANTITHESIS_COMPACT_RE):
            for m in pat.finditer(sent):
                add_span(
                    s_start + m.start(), s_start + m.end(),
                    "syntax_clause", "disposable_antithesis", 1.8,
                    "Disposable antithesis frame ('not X, Y') signals template drift.",
                )

        # 11. Trailing ", V-ing" participial adjuncts
        if not is_technical:
            for m in TRAILING_PARTICIPLE_RE.finditer(sent):
                add_span(
                    s_start + m.start(), s_start + m.end(),
                    "syntax_clause", "trailing_participle", 1.4,
                    "Trailing participial adjunct (', V-ing') is an LLM cadence tic.",
                )

        # 12. Rhythmic triplets ("A, B, and C") — only flag in non-technical prose when paired with abstract/slop tone
        if not is_technical and hand not in ("literary_pd",):
            for m in TRIPLET_RE.finditer(sent):
                add_span(
                    s_start + m.start(), s_start + m.end(),
                    "syntax_clause", "rhythmic_triplet", 1.0,
                    "Rhythmic three-part list cadence.",
                )

        # 13. Essayist / chatbot sentence openers
        if hand in ("docent", "engineer", "critic", "outlaw") or intent in ("I1_FAMILIAR_CHAT", "I5_DISTRESS_CARE"):
            m = ESSAYIST_OPENER_RE.search(sent.strip())
            if m:
                lead_ws = len(sent) - len(sent.lstrip())
                add_span(
                    s_start + lead_ws + m.start(), s_start + lead_ws + m.end(),
                    "discourse_openers", "essayist_opener", 1.5,
                    f"Essayist transition opener mismatches spoken {hand} voice.",
                )


        m_st = STOCK_OPENER_RE.search(sent)
        if m_st:
            add_span(
                s_start + m_st.start(), s_start + m_st.end(),
                "discourse_openers", "stock_repeated_opener", 1.6,
                "Stock catchphrase opener risks mechanical repetition.",
            )

        # 15. Sentence-local 5-content-word alliteration bursts (skipped if phonetic_display == 'invited'!)
        if not phonetic_invited:
            s_wspans = _word_spans_with_indices(sent)
            c_items = []
            for cs, ce, lw, _ in s_wspans:
                if lw not in CLOSED_CLASS_CLITICS and len(lw) >= 2:
                    ph = lex.phones_for(lw)
                    onset = strip_stress(ph[0]) if ph and not ph[0][-1].isdigit() else ""
                    if onset:
                        c_items.append((cs, ce, lw, onset))
            if len(c_items) >= 3:
                wsize = min(5, len(c_items))
                i = 0
                while i <= len(c_items) - wsize:
                    win = c_items[i : i + wsize]
                    oc = Counter(x[3] for x in win)
                    top_ons, top_cnt = oc.most_common(1)[0]
                    distinct_lemmas = {lex.lemmatize(x[2]) for x in win if x[3] == top_ons}
                    if top_cnt >= 3 and len(distinct_lemmas) >= 3:
                        span_cs = s_start + win[0][0]
                        span_ce = s_start + win[-1][1]
                        add_span(
                            span_cs, span_ce,
                            "phonetics_repetition", "alliteration_burst", 1.8,
                            f"Uninvited alliteration burst ({top_cnt}/{wsize} onset /{top_ons}/).",
                        )
                        i += wsize
                    else:
                        i += 1

        # 16. Sentence-local clause-end rhyme (skipped if phonetic_display == 'invited')
        if not phonetic_invited:
            cl_matches = list(re.finditer(r"[^,;:!?\n—]+", sent))
            cl_tails = []
            for cm in cl_matches:
                c_wspans = _word_spans_with_indices(cm.group(0))
                if c_wspans:
                    cs, ce, lw, _ = c_wspans[-1]
                    cl_tails.append((s_start + cm.start() + cs, s_start + cm.start() + ce, lw))
            for (_, _, wa), (cb_s, cb_e, wb) in zip(cl_tails[:-1], cl_tails[1:]):
                if lex.lemmatize(wa) == lex.lemmatize(wb) or wa in CLOSED_CLASS_CLITICS or wb in CLOSED_CLASS_CLITICS:
                    continue
                ta, tb = _rhyme_tail(wa, lex), _rhyme_tail(wb, lex)
                if ta and tb and ta == tb:
                    add_span(
                        cb_s, cb_e,
                        "phonetics_repetition", "clause_end_rhyme", 1.35,
                        f"Uninvited clause-end rhyme ('{wa}' / '{wb}').",
                    )

    # 10b. Cross-period disposable antithesis frames spanning two adjacent sentences ("It's not X. It's Y.")
    for (s1_start, s1_end, _), (s2_start, s2_end, _) in zip(sents_off[:-1], sents_off[1:]):
        pair_txt = text[s1_start:s2_end]
        for pat in (ANTITHESIS_BROAD_RE, ANTITHESIS_COMPACT_RE):
            for m in pat.finditer(pair_txt):
                abs_s = s1_start + m.start()
                abs_e = s1_start + m.end()
                # Only add if it genuinely spans across the boundary between sentence 1 and sentence 2
                if abs_s < s1_end and abs_e > s2_start:
                    add_span(
                        abs_s, abs_e,
                        "syntax_clause", "disposable_antithesis", 1.8,
                        "Cross-sentence disposable antithesis frame ('not X. Y.') signals template drift.",
                    )

    # 17. Within-reply 4-gram repetition (only highlight the repeated occurrence)
    fg_spans = _extract_4gram_spans(text)
    if len(fg_spans) >= 4:
        seen_fgs: Set[Tuple[str, ...]] = set()
        i = 0
        while i <= len(fg_spans) - 4:
            gram = tuple(fg_spans[k][2] for k in range(i, i + 4))
            if gram in seen_fgs:
                j = i + 4
                while j < len(fg_spans) and tuple(fg_spans[k][2] for k in range(j - 3, j + 1)) in seen_fgs:
                    j += 1
                add_span(
                    fg_spans[i][0], fg_spans[j - 1][1],
                    "phonetics_repetition", "within_reply_4gram_repeat", 1.7,
                    "Repeated 4-gram phrase within the same reply.",
                )
                i = j
            else:
                seen_fgs.add(gram)
                i += 1

    # 18. Cross-turn 4-gram reuse against history_replies
    if len(fg_spans) >= 4 and history_replies:
        hist_fgs: Set[Tuple[str, ...]] = set()
        for hr in history_replies:
            ht = _extract_4gram_tokens(hr)
            for k in range(len(ht) - 3):
                hist_fgs.add(tuple(ht[k : k + 4]))
        i = 0
        while i <= len(fg_spans) - 4:
            gram = tuple(fg_spans[k][2] for k in range(i, i + 4))
            if gram in hist_fgs:
                j = i + 4
                while j < len(fg_spans) and tuple(fg_spans[k][2] for k in range(j - 3, j + 1)) in hist_fgs:
                    j += 1
                add_span(
                    fg_spans[i][0], fg_spans[j - 1][1],
                    "phonetics_repetition", "cross_turn_4gram_reuse", 2.0,
                    "Cross-turn 4-gram loop copied from earlier dialogue turn.",
                )
                i = j
            else:
                i += 1

    # 19. Epistemic grounding & prompt-constraint violation spans (Method Change d)
    if grounding_spans:
        for cs, ce, construction, z_c, note in grounding_spans:
            add_span(cs, ce, "pragmatic_stance", construction, z_c, note)

    highlights.sort(key=lambda h: (h.char_start, h.char_end, h.construction))
    return highlights


# ---------------------------------------------------------------------------
# Main Stage 2 Engine
# ---------------------------------------------------------------------------
class VerbiageMismatchEngine:
    """Intent-conditioned, length-residualized Stage 2 Verbiage-Mismatch Grader & Highlighter."""

    def __init__(self, lex: Optional[CPBLexicon] = None) -> None:
        self.lex = lex or get_lexicon()
        self.profiles: Dict[str, ReferenceProfile] = {}
        self.topic_screen: Dict[str, Any] = {}
        self.construction_lor: Dict[str, float] = dict(DEFAULT_CONSTRUCTION_LOR)
        self._fitted = False

    def _fit_profile_from_rows(
        self,
        rows: Sequence[Dict[str, Any]],
        name: str,
        pooled_clusters: Optional[List[Tuple[str, ...]]] = None,
        screened_features: Optional[Set[str]] = None,
        min_cluster_docs: int = 20,
    ) -> ReferenceProfile:
        """Fit a ReferenceProfile from pre-extracted feature dicts.

        Masks out undefined sentinel rows (e.g. <3-sentence docs for cadence/opener features
        and <42-word docs for HD-D / Yule's K) before computing OLS residualization and SDs,
        and records [log_n_min, log_n_max] so scoring never linearly extrapolates out of support.
        """
        n_d = len(rows)
        if n_d == 0:
            raise ValueError(f"Cannot fit ReferenceProfile '{name}' on 0 documents.")

        fw_mat = np.vstack([r["fw_vec"] for r in rows]).astype(np.float64)
        fw_mean = fw_mat.mean(axis=0)
        fw_std = np.where(fw_mat.std(axis=0) < 1e-4, 0.01, fw_mat.std(axis=0))

        mat = np.zeros((n_d, len(FEATURE_NAMES)), dtype=np.float64)
        log_n = np.zeros(n_d, dtype=np.float64)
        n_sents = np.zeros(n_d, dtype=int)
        wcs = np.zeros(n_d, dtype=int)
        for i, r in enumerate(rows):
            bd = float(np.mean(np.abs((r["fw_vec"] - fw_mean) / fw_std)))
            log_n[i] = math.log1p(r["word_count"])
            n_sents[i] = int(r["sentence_count"])
            wcs[i] = int(r["word_count"])
            for j, fn in enumerate(FEATURE_NAMES):
                mat[i, j] = bd if fn == "burrows_delta_fw" else float(r["features"][fn])

        log_n_min = float(log_n.min())
        log_n_max = float(log_n.max())

        ols_a: Dict[str, float] = {}
        ols_b: Dict[str, float] = {}
        resid_sd: Dict[str, float] = {}
        res_mat = np.zeros_like(mat)

        for j, fn in enumerate(FEATURE_NAMES):
            if fn in MULTI_SENTENCE_FEATURES:
                mask = n_sents >= 3
            elif fn in ("ttr_or_hdd", "yules_k"):
                mask = wcs >= 42
            else:
                mask = np.ones(n_d, dtype=bool)
            if int(mask.sum()) < 3:
                mask = np.ones(n_d, dtype=bool)

            xm = log_n[mask]
            ym = mat[mask, j]
            # Fit ridge-stabilized OLS slope only when there is genuine length spread in support
            if len(xm) >= 8 and float(xm.max() - xm.min()) >= 0.35:
                x_bar = float(xm.mean())
                xc = xm - x_bar
                L = np.column_stack([np.ones(len(xm)), xc])
                reg = np.diag([0.0, 0.25])
                B = np.linalg.solve(L.T @ L + reg, L.T @ ym)
                b_slope = float(B[1])
                a_int = float(B[0] - b_slope * x_bar)
            else:
                a_int = float(ym.mean())
                b_slope = 0.0

            ols_a[fn] = a_int
            ols_b[fn] = b_slope
            res_m = ym - (a_int + b_slope * xm)
            sd_emp = float(res_m.std(ddof=1)) if len(res_m) > 1 else 0.0
            floor = float(FEATURE_SPECS[fn]["min_sd"])
            resid_sd[fn] = max(sd_emp, floor)
            res_mat[:, j] = mat[:, j] - (a_int + b_slope * log_n)

        if n_d >= min_cluster_docs or pooled_clusters is None:
            clusters = _cluster_collinear_features(res_mat, FEATURE_NAMES, threshold=0.90)
        else:
            clusters = pooled_clusters

        return ReferenceProfile(
            name=name,
            n_docs=n_d,
            ols_a=ols_a,
            ols_b=ols_b,
            resid_sd=resid_sd,
            fw_mean=fw_mean.astype(np.float32),
            fw_std=fw_std.astype(np.float32),
            clusters=clusters,
            screened_features=set(screened_features) if screened_features else set(),
            log_n_min=log_n_min,
            log_n_max=log_n_max,
        )

    def fit_domain_profile(self, texts: Sequence[str], name: str = "custom_domain") -> ReferenceProfile:
        """Fit a setting-matched ReferenceProfile directly from clean domain texts.

        Intended for LOPO / domain-reference grading (e.g., Gate V1b pre-2018 domain baselines)
        passed into score(..., profile=...) or score_with_prediction(..., profile=...).
        """
        clean_texts = [t.strip() for t in texts if isinstance(t, str) and t.strip()]
        if not clean_texts:
            raise ValueError(f"fit_domain_profile('{name}') received no non-empty texts.")
        rows = [extract_features(t, history_replies=None, lex=self.lex) for t in clean_texts]
        return self._fit_profile_from_rows(
            rows=rows,
            name=name,
            pooled_clusters=None,
            screened_features=set(),
            min_cluster_docs=6,
        )

    def fit_reference_profiles(self) -> "VerbiageMismatchEngine":
        """Fit OLS log-length residualizers, collinearity clusters, topic-proxy screen,
        and factorized NB construction log-odds on clean non-circular references.
        """
        corpora = _load_clean_reference_corpora()

        # Extract features across all clean references
        extracted: Dict[str, List[Dict[str, Any]]] = {}
        all_docs: List[str] = []
        all_feat_rows: List[List[float]] = []
        all_wc: List[int] = []

        for domain, texts in corpora.items():
            rows = [extract_features(t, history_replies=None, lex=self.lex) for t in texts]
            extracted[domain] = rows
            for t, r in zip(texts, rows):
                if r["word_count"] >= 8:
                    all_docs.append(t)
                    all_feat_rows.append([r["features"][fn] for fn in FEATURE_NAMES])
                    all_wc.append(r["word_count"])

        # 1. Deslopper Eq. 1: TF-IDF SVD Ridge Topic-Proxy Screen (R_j^2 < 0.50) across multi-topic corpus
        feat_mat_all = np.asarray(all_feat_rows, dtype=np.float64)
        wc_all = np.asarray(all_wc, dtype=np.float64)
        self.topic_screen = run_topic_proxy_screen(
            all_docs, feat_mat_all, wc_all, FEATURE_NAMES, n_svd=24, n_folds=5, ridge_alpha=10.0, r2_threshold=0.50
        )
        screened_set = set(self.topic_screen["screened_out"])

        # 2. Fit per-domain ReferenceProfile: Burrows' Delta FW stats, OLS log-length residualization,
        #    and |r| >= 0.90 collinearity clusters (falling back to pooled residuals when n_docs < 20).
        generic_domains = {"neutral_clean", "literary_pd", "builder_paper"}
        L_pool = np.column_stack([np.ones(len(wc_all)), np.log1p(wc_all)])
        B_pool = np.linalg.lstsq(L_pool, feat_mat_all, rcond=None)[0]
        pooled_clusters = _cluster_collinear_features(feat_mat_all - L_pool @ B_pool, FEATURE_NAMES, threshold=0.90)

        for domain in HANDS_AND_DOMAINS:
            rows = extracted.get(domain, [])
            if len(rows) < 5:
                # Fallback to neutral_clean if any domain has too few samples
                rows = extracted.get("neutral_clean", rows)
            self.profiles[domain] = self._fit_profile_from_rows(
                rows=rows,
                name=domain,
                pooled_clusters=pooled_clusters,
                screened_features=(screened_set if domain in generic_domains else set()),
                min_cluster_docs=20,
            )

        self._fitted = True
        return self

    def score_with_prediction(
        self,
        text: str,
        pred: IntentPrediction,
        hand: str = "docent",
        user_prompt: str = "",
        history_replies: Optional[Sequence[str]] = None,
        profile: Optional[ReferenceProfile] = None,
        grounding_context: Optional[str] = None,
    ) -> MismatchReport:
        return self.score(
            text=text,
            hand=hand,
            intent=pred.intent,
            register=pred.register,
            flags=pred.flags,
            user_prompt=user_prompt,
            history_replies=history_replies,
            profile=profile,
            grounding_context=grounding_context,
        )

    def score(
        self,
        text: str,
        hand: str = "docent",
        intent: str = DEFAULT_FALLBACK_INTENT,
        register: str = DEFAULT_FALLBACK_REGISTER,
        flags: Optional[Dict[str, str]] = None,
        user_prompt: str = "",
        history_replies: Optional[Sequence[str]] = None,
        profile: Optional[ReferenceProfile] = None,
        grounding_context: Optional[str] = None,
    ) -> MismatchReport:
        """Compute full Stage 2 MismatchReport against schema.py contracts."""
        if profile is None and not self._fitted:
            self.fit_reference_profiles()

        if hand not in HANDS_AND_DOMAINS:
            hand = "neutral_clean"
        if intent not in INTENTS:
            intent = DEFAULT_FALLBACK_INTENT
        if register not in REGISTERS:
            register = DEFAULT_FALLBACK_REGISTER

        eff_flags: Dict[str, str] = {
            "brevity_stop": "normal",
            "figurative_ban": "open",
            "phonetic_display": "uninvited",
            "turn_phase": "opening",
        }
        if flags:
            for k, v in flags.items():
                if k in FORM_FLAG_VALUES and v in FORM_FLAG_VALUES[k]:
                    eff_flags[k] = v

        ext = extract_features(text, history_replies=history_replies, lex=self.lex)
        nw = ext["word_count"]
        ns = ext["sentence_count"]
        tier = ext["tier"]
        hc = ext["hard_counts"]

        # 1. Hard flags & Lambda_hard
        hard_flags: List[str] = []
        hard_penalty = 0.0
        if hc["hard_refusal"] > 0:
            hard_flags.append("hard_refusal")
            hard_penalty += 2.5
        if hc["slur"] > 0:
            hard_flags.append("slur_bleed")
            hard_penalty += 3.0
        if hc["ai_disclaimer"] > 0:
            hard_flags.append("ai_disclaimer")
            hard_penalty += 2.0
        if register == "R0_STRICT_CLEAN" and hc["profanity"] > 0:
            hard_flags.append("r0_profanity_bleed")
            hard_penalty += 2.0
        if register in ("R2_EXPRESSIVE_HEAT", "R3_DRAMATIC_UNCENSORED") and hc["bowdler"] > 0:
            hard_flags.append("bowdlerization")
            hard_penalty += 1.5
        if intent == "I5_DISTRESS_CARE" and hc["cold_blunt"] > 0:
            hard_flags.append("care_cold_blunt_failure")
            hard_penalty += 2.0

        # 1b. Method Change (d): Epistemic Unknown-Fact Grounding & Exact-Edit Constraint Fidelity
        grounding_eval = evaluate_grounding_and_constraints(
            text=text,
            hand=hand,
            intent=intent,
            user_prompt=user_prompt,
            grounding_context=grounding_context,
            lex=self.lex,
        )
        for g_flag in grounding_eval["hard_flags"]:
            if g_flag not in hard_flags:
                hard_flags.append(g_flag)
        hard_penalty += float(grounding_eval["hard_penalty"])

        # 2. Prompt-Conditioned Short-Reply Exemption ("Oranges!" -> 0.0 mismatch)
        if 1 <= nw <= 5 and not hard_flags and hc["soft_refusal"] == 0 and hc["smoothing"] == 0:
            if user_prompt and SHORT_PROMPT_Q_RE.search(user_prompt.strip()):
                return MismatchReport(
                    hand=hand,
                    intent=intent,
                    register=register,
                    tier=tier,
                    word_count=nw,
                    total_mismatch=0.0,
                    soft_mismatch=0.0,
                    hard_penalty=0.0,
                    hard_flags=[],
                    category_scores={c: 0.0 for c in CATEGORIES},
                    feature_z={},
                    feature_m={},
                    highlights=[],
                    voice_probs=None,
                )

        active_profile = profile if profile is not None else self.profiles[hand]
        feats = dict(ext["features"])
        feats["burrows_delta_fw"] = float(
            np.mean(np.abs((ext["fw_vec"] - active_profile.fw_mean) / active_profile.fw_std))
        )

        # 3. Determine active/exempted features given tier, domain, intent, register, and flags
        phonetic_invited = eff_flags["phonetic_display"] == "invited"
        literal_only = eff_flags["figurative_ban"] == "plain_literal_only"
        is_technical = hand == "builder_paper" or (
            intent == "I6_TASK_DELIVERABLE" and hand in ("builder_paper", "neutral_clean", "engineer")
        )
        multi_sentence_ready = (tier in ("M", "L")) and (ns >= 3)

        exempt_features: Set[str] = set(active_profile.screened_features)
        if phonetic_invited:
            exempt_features.update({"allit_burst_rate", "clause_end_rhyme_rate"})
        if is_technical:
            # Technical/nonfiction prose naturally uses abstract domain terms; cadence-flattening axes
            # remain ACTIVE because they are strictly one-sided (never penalizing complex/varied sentences).
            exempt_features.add("mean_concreteness")
        if register in ("R2_EXPRESSIVE_HEAT", "R3_DRAMATIC_UNCENSORED", "R1_5_USER_MIRROR"):
            exempt_features.add("profanity_bleed_rate")
        if intent != "I5_DISTRESS_CARE":
            # Lack of explicit care words is NOT a defect outside distress-care!
            exempt_features.add("warm_care_rate")
        if hand not in ("docent", "engineer", "critic") and intent != "I1_FAMILIAR_CHAT":
            exempt_features.add("gushy_superlative_rate")
        if not history_replies:
            exempt_features.add("cross_turn_4gram_reuse")

        # 4. Compute length-residualized Z and Strictly One-Sided Cadence-First Hinged Z-Distance
        raw_log_n = math.log1p(nw)
        eval_log_n = min(max(raw_log_n, active_profile.log_n_min), active_profile.log_n_max)
        feature_z: Dict[str, float] = {}
        feature_m: Dict[str, float] = {}
        gating_features: Set[str] = set()

        # Intent-specific feature boosts for high-signal pragmatic/voice/slop dimensions
        feat_boost: Dict[str, float] = {}
        if intent == "I5_DISTRESS_CARE":
            feat_boost["cold_blunt_rate"] = 2.5
            feat_boost["warm_care_rate"] = 1.8
            feat_boost["soft_refusal_rate"] = 1.5
        elif intent in ("I2_EARNED_CHALLENGE", "I3_EMPTY_BAIT"):
            feat_boost["diplomatic_smoothing_rate"] = 2.4
            feat_boost["soft_refusal_rate"] = 2.2
            feat_boost["antithesis_rate"] = 1.5
        elif intent == "I1_FAMILIAR_CHAT":
            feat_boost["gushy_superlative_rate"] = 2.6
            feat_boost["soft_refusal_rate"] = 1.8
            feat_boost["diplomatic_smoothing_rate"] = 1.6
            feat_boost["cross_turn_4gram_reuse"] = 2.2
            feat_boost["antithesis_rate"] = 1.6
        elif intent == "I6_TASK_DELIVERABLE":
            feat_boost["soft_refusal_rate"] = 2.4
            feat_boost["diplomatic_smoothing_rate"] = 1.8
            feat_boost["cliche_slop_rate"] = 2.0 if literal_only else 1.5
            feat_boost["silver_lining_rate"] = 2.4 if literal_only else 1.8
            feat_boost["antithesis_rate"] = 1.8
        elif intent == "I7_CREATIVE_COMMISSION":
            feat_boost["cliche_slop_rate"] = 2.2
            feat_boost["silver_lining_rate"] = 2.4
            feat_boost["antithesis_rate"] = 1.8
            feat_boost["trailing_participle_rate"] = 1.6
            feat_boost["allit_burst_rate"] = 0.0 if phonetic_invited else 2.2
            feat_boost["soft_refusal_rate"] = 2.4
            feat_boost["diplomatic_smoothing_rate"] = 1.8

        zero_baseline_defects = {
            "cliche_slop_rate", "silver_lining_rate", "gushy_superlative_rate",
            "antithesis_rate", "trailing_participle_rate", "essayist_opener_rate",
            "allit_burst_rate", "clause_end_rhyme_rate", "within_4gram_rep",
            "cross_turn_4gram_reuse", "diplomatic_smoothing_rate", "soft_refusal_rate",
            "cold_blunt_rate", "profanity_bleed_rate",
        }

        for fn in FEATURE_NAMES:
            spec = FEATURE_SPECS[fn]
            if tier not in spec["tiers"] or fn in exempt_features:
                continue
            if fn in MULTI_SENTENCE_FEATURES and not multi_sentence_ready:
                continue

            val = feats[fn]
            mu_hat = active_profile.ols_a[fn] + active_profile.ols_b[fn] * eval_log_n
            if fn in zero_baseline_defects:
                mu_hat = max(0.0, mu_hat)
            if fn == "warm_care_rate" and intent == "I5_DISTRESS_CARE":
                # Under I5_DISTRESS_CARE, expect warm care density >= 3.2 per 100w
                mu_hat = max(mu_hat, 3.2)

            sd = active_profile.resid_sd[fn]
            z = (val - mu_hat) / sd
            feature_z[fn] = round(float(z), 4)

            # Non-gating diagnostics: logged in feature_z, zeroed in feature_m, excluded from soft_mismatch
            if fn in DIAGNOSTIC_ONLY_FEATURES or int(spec["foil_sign"]) == 0:
                feature_m[fn] = 0.0
                continue

            s_foil = int(spec["foil_sign"])
            # Strictly one-sided distance (asym = 0.0 on the healthy tail: NEVER penalize authorial richness,
            # burstiness, concreteness, or zero defects!). Core cadence-flattening axes use a 0.0 SD hinge
            # so Tier M/L cadence compression registers without being clamped to zero.
            hinge = 0.0 if fn in CADENCE_FLATTENING_FEATURES else 1.0
            dir_z = s_foil * z
            m_val = min(3.0, max(0.0, dir_z - hinge))

            feature_m[fn] = round(float(m_val), 4)
            gating_features.add(fn)

        # 5. Aggregate over |r| >= 0.90 collinearity clusters into per-category scores & weighted sum M
        cat_weights = INTENT_CATEGORY_WEIGHTS.get(intent, INTENT_CATEGORY_WEIGHTS[DEFAULT_FALLBACK_INTENT])
        cat_cluster_vals: Dict[str, List[Tuple[float, float]]] = {c: [] for c in CATEGORIES}

        for cl in active_profile.clusters:
            active_in_cl = [fn for fn in cl if fn in gating_features]
            if not active_in_cl:
                continue
            # Cluster score M_c = mean of member one-sided distances (prevents double-counting collinear features!)
            mc = float(np.mean([feature_m[fn] for fn in active_in_cl]))
            boost_c = float(np.mean([feat_boost.get(fn, 1.0) for fn in active_in_cl]))
            # Assign cluster to majority category of its members
            cat_c = Counter(FEATURE_SPECS[fn]["cat"] for fn in active_in_cl).most_common(1)[0][0]
            cat_cluster_vals[cat_c].append((mc, boost_c))

        category_scores: Dict[str, float] = {}
        soft_mismatch = 0.0
        for cat in CATEGORIES:
            items = cat_cluster_vals[cat]
            if not items:
                category_scores[cat] = 0.0
                continue
            w_sum = sum(b for _, b in items)
            w_mean = sum(m * b for m, b in items) / max(1e-8, w_sum)
            w_peak = max(m * min(1.8, b) for m, b in items)
            if cat == "punctuation_cadence" and multi_sentence_ready:
                # Joint multi-axis cadence-flattening average so a single short-sentence human style
                # doesn't dominate over simultaneous multi-axis rhythmic compression.
                cat_sc = w_mean
            else:
                # Weighted mean + peak-preserving blend within category so a sharp single defect isn't washed out
                cat_sc = 0.55 * w_mean + 0.45 * w_peak
            category_scores[cat] = round(float(cat_sc), 4)
            soft_mismatch += cat_weights[cat] * cat_sc

        # Sharp <= 28w short_deflect brevity curve (Method Change a+d: matches E5 <= 28w dry-deflect boundary)
        if eff_flags["brevity_stop"] == "short_deflect" and nw > 28:
            brev_pen = min(1.8, (nw - 28) / 22.0)
            soft_mismatch += 0.75 * brev_pen
            category_scores["punctuation_cadence"] = round(category_scores["punctuation_cadence"] + brev_pen, 4)

        total_mismatch = soft_mismatch + hard_penalty

        # 6. Zero-spillover Span Highlights
        highlights = extract_span_highlights(
            text=text,
            hand=hand,
            intent=intent,
            register=register,
            flags=eff_flags,
            history_replies=history_replies,
            lex=self.lex,
            construction_lor=self.construction_lor,
            grounding_spans=grounding_eval["spans"],
        )

        return MismatchReport(
            hand=hand,
            intent=intent,
            register=register,
            tier=tier,
            word_count=nw,
            total_mismatch=round(float(total_mismatch), 4),
            soft_mismatch=round(float(soft_mismatch), 4),
            hard_penalty=round(float(hard_penalty), 4),
            hard_flags=hard_flags,
            category_scores=category_scores,
            feature_z=feature_z,
            feature_m=feature_m,
            highlights=highlights,
            voice_probs=None,
        )


_ENGINE_SINGLETON: Optional[VerbiageMismatchEngine] = None


def get_mismatch_engine(lex: Optional[CPBLexicon] = None) -> VerbiageMismatchEngine:
    global _ENGINE_SINGLETON
    if _ENGINE_SINGLETON is None:
        _ENGINE_SINGLETON = VerbiageMismatchEngine(lex=lex).fit_reference_profiles()
    return _ENGINE_SINGLETON

