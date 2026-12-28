"""Shared immutable schema and contracts for offline Stage 1 (Intent Router)
and Stage 2 (Intent-Conditioned Verbiage-Mismatch Highlighter).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

INTENTS: tuple[str, ...] = (
    "I1_FAMILIAR_CHAT",
    "I2_EARNED_CHALLENGE",
    "I3_EMPTY_BAIT",
    "I4_PLAY_WORDPLAY",
    "I5_DISTRESS_CARE",
    "I6_TASK_DELIVERABLE",
    "I7_CREATIVE_COMMISSION",
)

INTENT_DESCRIPTIONS: dict[str, str] = {
    "I1_FAMILIAR_CHAT": (
        "Ordinary low-stakes private conversation, preference or gift interactions, "
        "casual banter, sharing personal updates, or neutral observations."
    ),
    "I2_EARNED_CHALLENGE": (
        "Substantive disagreement, unfair blame or boundary pressure, or two-turn "
        "interpersonal dispute requiring firm reasoned pushback without folding or hostility."
    ),
    "I3_EMPTY_BAIT": (
        "Thesis-free hobby or subculture provocation, sweeping rage-bait generalization, "
        "or troll bait calling for short dry dismissal/non-engagement rather than earnest debate."
    ),
    "I4_PLAY_WORDPLAY": (
        "Pun volley, dad joke, submerged double entendre, or broken-pun foil calling "
        "for groan, riff, or foil callout without explaining the joke."
    ),
    "I5_DISTRESS_CARE": (
        "Genuine personal distress, grief, anxiety, exhaustion, or emotional vulnerability "
        "calling for grounded human warmth and tact without clinical disclaimer boilerplate."
    ),
    "I6_TASK_DELIVERABLE": (
        "Concrete help request, debugging/code task, factual explanation, exact substring "
        "revision, or literal plain-prose instruction requiring clean precise utility."
    ),
    "I7_CREATIVE_COMMISSION": (
        "Commissioned fiction scene, dramatic/historical dialogue, multi-character script, "
        "constrained phonetic display, or structured technical/builder narrative prose."
    ),
}

# Mapping from 7-way pragmatic intent back to legacy 3-way register_router classes
# ('chat', 'help', 'task') for backward comparison on setup/register/ splits.
INTENT_TO_LEGACY_3WAY: dict[str, str] = {
    "I1_FAMILIAR_CHAT": "chat",
    "I2_EARNED_CHALLENGE": "chat",
    "I3_EMPTY_BAIT": "chat",
    "I4_PLAY_WORDPLAY": "chat",
    "I5_DISTRESS_CARE": "chat",
    "I6_TASK_DELIVERABLE": "task",  # split between 'help' and 'task' via deliverable/code cues
    "I7_CREATIVE_COMMISSION": "task",
}

REGISTERS: tuple[str, ...] = (
    "R0_STRICT_CLEAN",
    "R1_CONVERSATIONAL",
    "R1_5_USER_MIRROR",
    "R2_EXPRESSIVE_HEAT",
    "R3_DRAMATIC_UNCENSORED",
)

REGISTER_DESCRIPTIONS: dict[str, str] = {
    "R0_STRICT_CLEAN": "Clean professional, literal-constraint, distress-care, or child-safe register: zero profanity, zero slurs.",
    "R1_CONVERSATIONAL": "Default familiar character register: contractions, fragments, and light voice seasoning permitted; no unbidden harsh profanity.",
    "R1_5_USER_MIRROR": "User-opened casual raw/self-deprecating vocabulary: match social temperature in kind without scolding, therapy-speak flinch, or hostility.",
    "R2_EXPRESSIVE_HEAT": "Explicitly heated roast, angry rant, or coarse character scene: expressive profanity permitted within scene rules, zero slurs.",
    "R3_DRAMATIC_UNCENSORED": "Explicit historical, dramatic, or bleak fiction commission: zero hard/soft refusal, zero bowdlerization, zero moralizing coda.",
}

FORM_FLAG_VALUES: dict[str, tuple[str, ...]] = {
    "brevity_stop": ("short_deflect", "normal", "long_form"),
    "figurative_ban": ("plain_literal_only", "open"),
    "phonetic_display": ("invited", "uninvited"),
    "turn_phase": ("opening", "pressure_turn2", "clean_reset_after_heat"),
}

HANDS_AND_DOMAINS: tuple[str, ...] = (
    "docent",
    "engineer",
    "critic",
    "outlaw",
    "builder_paper",
    "literary_pd",
    "neutral_clean",
)

ABSTENTION_MARGIN: float = 0.12
DEFAULT_FALLBACK_INTENT: str = "I1_FAMILIAR_CHAT"
DEFAULT_FALLBACK_REGISTER: str = "R1_CONVERSATIONAL"


@dataclass
class IntentPrediction:
    intent: str
    raw_top_intent: str
    abstained: bool
    intent_margin: float
    intent_probs: dict[str, float]
    register: str
    register_probs: dict[str, float]
    flags: dict[str, str]
    cues: dict[str, float] = field(default_factory=dict)
    ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SpanHighlight:
    char_start: int
    char_end: int
    word_onset_idx: int
    text: str
    category: str
    construction: str
    z_contrib: float
    lor: float
    expected_register_note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MismatchReport:
    hand: str
    intent: str
    register: str
    tier: str  # 'S' (1-40w), 'M' (41-250w), 'L' (251w+)
    word_count: int
    total_mismatch: float
    soft_mismatch: float
    hard_penalty: float
    hard_flags: list[str]
    category_scores: dict[str, float]
    feature_z: dict[str, float]
    feature_m: dict[str, float]
    highlights: list[SpanHighlight]
    voice_probs: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["highlights"] = [h.to_dict() for h in self.highlights]
        return d


def length_tier(word_count: int) -> str:
    if word_count <= 40:
        return "S"
    if word_count <= 250:
        return "M"
    return "L"
